import json
from abc import ABC, abstractmethod
from types import SimpleNamespace
from typing import Any

from pydantic import BaseModel, ConfigDict

from agent_sample.tools import format_toolcall_observation_messages, parse_toolcall_actions
from utils import show_response


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")  # 오타 난 설정은 무시하지 않고 에러를 낸다

    name: str
    observation_template: str
    format_error_template: str
    model_kwargs: dict[str, Any] = {}  # LangChain 모델에 그대로 전달 (temperature, max_tokens 등)


class Model(ABC):
    config_class: type[ModelConfig] = ModelConfig
    default_kwargs: dict[str, Any] = {"timeout": 30, "max_retries": 1}
    config: ModelConfig

    def __init__(self, *, tools: list[dict], **kwargs):
        self.config = self.config_class(**kwargs)
        self.tools = tools
        self.client = self._create_client(self.default_kwargs | self.config.model_kwargs)

    @abstractmethod
    def _create_client(self, kwargs: dict[str, Any]):
        """LangChain chat model을 만든다"""

    @abstractmethod
    def _finish_reason(self, response) -> str | None:
        """응답이 끝난 이유. 토큰 한도로 잘렸으면 "length"로 통일한다"""

    def query(self, messages: list[dict]) -> dict:
        # extra는 우리만 보는 메모라서 빼고 보낸다
        api_messages = [{k: v for k, v in m.items() if k != "extra"} for m in messages]
        response = self.client.bind_tools(self.tools).invoke(api_messages)
        show_response(response)

        # LangChain 모양 → 우리 messages에 저장할 모양
        tool_calls = [
            {
                "id": tc["id"],
                "type": "function",
                "function": {"name": tc["name"], "arguments": json.dumps(tc["args"])},
            }
            for tc in response.tool_calls
        ]
        actions = parse_toolcall_actions(
            [SimpleNamespace(id=tc["id"], function=SimpleNamespace(**tc["function"])) for tc in tool_calls],
            format_error_template=self.config.format_error_template,
            template_kwargs={"finish_reason": self._finish_reason(response)},
        )
        return {
            "role": "assistant",
            "content": response.text,
            "tool_calls": tool_calls,
            "extra": {"actions": actions},
        }

    def format_message(self, **kwargs) -> dict:
        return kwargs

    def format_observation_messages(
        self, message: dict, outputs: list[dict], template_vars: dict | None = None
    ) -> list[dict]:
        return format_toolcall_observation_messages(
            actions=message["extra"]["actions"],
            outputs=outputs,
            observation_template=self.config.observation_template,
            template_vars=template_vars,
        )