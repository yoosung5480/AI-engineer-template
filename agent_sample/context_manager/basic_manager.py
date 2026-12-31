import json
from abc import ABC, abstractmethod

from pydantic import BaseModel, ConfigDict


CHARS_PER_TOKEN = 4
"""토큰 수를 어림할 때 쓰는 토큰당 글자 수"""



class ContextConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")  # 오타 난 설정은 에러를 낸다

    threshold: float = 0.9
    """context window의 이 비율에 도달하면 줄인다"""


class ContextManager(ABC):
    """context가 차면 agent.context_start를 뒤로 옮긴다. 줄였으면 True를 반환한다"""
    config_class: type[ContextConfig] = ContextConfig

    def __init__(self, **kwargs):
        self.config = self.config_class(**kwargs)
        self.n_shrinks = 0

    def __call__(self, agent) -> bool:
        messages = agent.visible_messages()
        context_window = agent.model.context_window
        tokens = estimate_context_tokens(agent.model, messages)
        if tokens is None or tokens < self.config.threshold * context_window:
            return False

        new_start = self._shrink(agent, messages)
        if new_start is None:
            return False
        agent.logger.info(
            f"{type(self).__name__}: ~{tokens}/{context_window} tokens, start {agent.context_start} -> {new_start}"
        )
        agent.context_start = new_start
        self.n_shrinks += 1
        return True

    @abstractmethod
    def _shrink(self, agent, messages: list[dict]) -> int | None:
        """새 context_start를 반환한다. 줄일 수 없으면 None"""


def is_assistant_message(message: dict) -> bool:
    return message.get("role") == "assistant"


def estimate_tokens(message: dict) -> int:
    """메시지 하나의 토큰 수를 글자 수로 어림한다"""
    payload = {k: v for k, v in message.items() if k != "extra"}
    return len(json.dumps(payload, default=str)) // CHARS_PER_TOKEN


def estimate_context_tokens(model, messages: list[dict]) -> int | None:
    """마지막 모델 응답이 보고한 토큰 수 + 그 뒤에 붙은 메시지의 추정치. 알 수 없으면 None"""
    for i in reversed(range(len(messages))):
        if is_assistant_message(messages[i]):
            tokens = model.get_total_tokens(messages[i])
            return None if tokens is None else tokens + sum(estimate_tokens(m) for m in messages[i + 1 :])
    return None
