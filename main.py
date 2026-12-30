"""
## 해야할일
mini-swe-bench 코드를 뜯어서 나만의 agent 루프를 구성하고, 이걸 실험삼아 돌려볼거임.

"""

import platform
from pathlib import Path
import json
from types import SimpleNamespace
import yaml
from dotenv import load_dotenv
from openai import OpenAI
from langchain_anthropic import ChatAnthropic

from agent_sample.agents import AgentConfig, DefaultAgent
from agent_sample.tools import parse_toolcall_actions, format_toolcall_observation_messages, BASH_TOOL, POWERSHELL_TOOL
from agent_sample.runner import LocalEnvironment, LocalEnvironmentConfig, run_command
from utils import show_response

load_dotenv()

class OpenAIModel:
    def __init__(self, name, config):
        self.client = OpenAI()
        self.name = name
        self.config = config  # yaml의 model 부분

    def query(self, messages):
        # extra는 우리만 보는 메모라서 빼고 보낸다
        api_messages = [{k: v for k, v in m.items() if k != "extra"} for m in messages]
        response = self.client.chat.completions.create(
            model=self.name, messages=api_messages, tools=[BASH_TOOL]
        )

        show_response(response)
        
        choice = response.choices[0]

        # LLM의 tool_calls → 실행할 actions
        actions = parse_toolcall_actions(
            choice.message.tool_calls or [],
            format_error_template=self.config["format_error_template"],
            template_kwargs={"finish_reason": choice.finish_reason},
        )

        message = choice.message.model_dump(exclude_none=True)  # 객체 → dict
        message["extra"] = {"actions": actions}
        return message

    def format_message(self, **kwargs):
        return kwargs

    def format_observation_messages(self, message, outputs, template_vars):
        return format_toolcall_observation_messages(
            actions=message["extra"]["actions"],
            outputs=outputs,
            observation_template=self.config["observation_template"],
            template_vars=template_vars,
        )


class AnthropicModel:
    def __init__(self, name, config):
        self.client = ChatAnthropic(
            model="claude-haiku-5-5",
            max_tokens=2048,
            timeout=30,
            max_retries=1,
        )
        self.name = name
        self.config = config  # yaml의 model 부분

    def query(self, messages):
        # extra는 우리만 보는 메모라서 빼고 보낸다
        api_messages = [{k: v for k, v in m.items() if k != "extra"} for m in messages]
        response = self.client.bind_tools([BASH_TOOL, POWERSHELL_TOOL]).invoke(api_messages)

        # LangChain 모양 → 우리 messages에 저장할 모양
        tool_calls = [
            {
                "id": tc["id"],
                "type": "function",
                "function": {"name": tc["name"], "arguments": json.dumps(tc["args"])},
            }
            for tc in response.tool_calls
        ]

        show_response(response)

        stop_reason = response.response_metadata.get("stop_reason")
        actions = parse_toolcall_actions(
            [SimpleNamespace(id=tc["id"], function=SimpleNamespace(**tc["function"])) for tc in tool_calls],
            format_error_template=self.config["format_error_template"],
            template_kwargs={"finish_reason": "length" if stop_reason == "max_tokens" else stop_reason},
        )

        return {
            "role": "assistant",
            "content": response.text,
            "tool_calls": tool_calls,
            "extra": {"actions": actions},
        }


    def format_message(self, **kwargs):
        return kwargs

    def format_observation_messages(self, message, outputs, template_vars):
        return format_toolcall_observation_messages(
            actions=message["extra"]["actions"],
            outputs=outputs,
            observation_template=self.config["observation_template"],
            template_vars=template_vars,
        )

'''
# 문제점

1. openAI 용 langchain만 특화돼있음. 인터페이스 객체가 필요한 파트는 1개가 아니다.
    - Model
    - message 형식
    - OS문제
        - bash
        - powershell
        - 인코딩문제

'''

def test():
    config = yaml.safe_load(Path("agent_sample/mini.yaml").read_text(encoding="utf-8"))
    model = AnthropicModel("claude-haiku-5-5", config["model"])
    env = LocalEnvironment(**config["environment"])
    agent = DefaultAgent(model, env, **(config["agent"] | {"step_limit": 10}))

    result = agent.run("현재 폴더에서 lang-graph의 branch관련 코드가 설명돼있는 파일 위치를 찾아서 반환해", **platform.uname()._asdict())

    print("\n종료:", result)
    for message in agent.messages:
        print(f"\n[{message['role']}] {message.get('content')}")
        print("  actions:", message.get("extra", {}).get("actions"))
    return config, model, env, agent, result

test()
