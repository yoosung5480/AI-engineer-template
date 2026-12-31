"""
## 해야할일
mini-swe-bench 코드를 뜯어서 나만의 agent 루프를 구성하고, 이걸 실험삼아 돌려볼거임.

"""

from pathlib import Path
import logging

from dotenv import load_dotenv

from agent_sample.agents.agents import DefaultAgent
from agent_sample.environments.docker import DockerEnvironment
from agent_sample.environments.local import LocalEnvironment
from agent_sample.model import create_model

from agent_sample.agents.agents import CompactContextAgent, DefaultAgent, TruncateAgent

# 압축될 때마다 한 줄씩 출력
logging.basicConfig(format="%(message)s")
logging.getLogger("agent").setLevel(logging.INFO)

AGENTS = {"none": DefaultAgent, "truncate": TruncateAgent, "compact": CompactContextAgent}



load_dotenv()

TEST_WORKSPACE = Path(r"C:\Users\Jeong.YS.26\Desktop\personal\my_benchmark\context_test")
TASK = "여기서 숫자맞추기 게임을해. 답지를 여는 부정행위는 금지야. 숫자를 맞춰가며 오차를 토대로 너가 실험하며 점점 추론해."

CLAUDE = {
    "provider": "anthropic",
    "name": "claude-haiku-5-5",
    "model_kwargs": {
        "max_tokens": 8000,
        "model_kwargs": {"cache_control": {"type": "ephemeral"}},
    },
}


GPT = {
    "provider": "openai", 
    "name": "gpt-5.4-mini", 
    "model_kwargs": {}
    }


def make_env(kind):
    workspace = TEST_WORKSPACE
    workspace.mkdir(parents=True, exist_ok=True)
    if kind == "docker":
        return DockerEnvironment(
            image="python:3.13-slim",
            cwd="/workspace",
            run_args=["--rm", "-v", f"{workspace}:/workspace"],
        )
    return LocalEnvironment(cwd=str(workspace))


def test(strategy="compact", context_window=4000, threshold=0.9, step_limit=20, kind="local", model_config=CLAUDE):
    env = make_env(kind)
    try:
        config = env.os_profile.config

        # 한도는 모델에 준다
        model = create_model(
            config["model"] | model_config | {"context_window": context_window},
            tools=env.tools,
        )

        # 전략은 클래스로 고르고, 기준은 context로 준다
        agent = AGENTS[strategy](
            model,
            env,
            **(config["agent"] | {"step_limit": step_limit, "context": {"threshold": threshold}}),
        )
        result = agent.run(TASK)
    finally:
        if kind == "docker":
            env.cleanup()

    print("\n종료:", result)
    print("전체 기록:", len(agent.messages), "/ 마지막에 보이는 메시지:", len(agent.visible_messages()))
    return config, model, env, agent, result


# if __name__ == "__main__":
#     test("compact", context_window=4000)