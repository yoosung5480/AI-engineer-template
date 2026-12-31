"""
## 해야할일
mini-swe-bench 코드를 뜯어서 나만의 agent 루프를 구성하고, 이걸 실험삼아 돌려볼거임.

"""

from pathlib import Path

from dotenv import load_dotenv

from agent_sample.agents import DefaultAgent
from agent_sample.environments.docker import DockerEnvironment
from agent_sample.environments.local import LocalEnvironment
from agent_sample.model import create_model

load_dotenv()

TEST_WORKSPACE = Path(r"C:\Users\Jeong.YS.26\Desktop\personal\my_benchmark\docker_test")
TASK = "여기서 helloworld.py을 만들어서 구구단 3단을 text파일에 출력하고, goodbye로 수정하고 다시 그 결과도 다른 텍스트파일에 출력해"

CLAUDE = {
    "provider": "anthropic", 
    "name": "claude-haiku-5-5", 
    "model_kwargs": 
        {
        "max_tokens": 4096
        }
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


def test(kind="local", model_config=CLAUDE):
    env = make_env(kind)
    try:
        config = env.os_profile.config
        # yaml의 model(템플릿) + 고른 모델 설정. 겹치면 오른쪽이 이긴다
        model = create_model(config["model"] | model_config, tools=env.tools)
        agent = DefaultAgent(model, env, **(config["agent"] | {"step_limit": 10}))
        result = agent.run(TASK)
    finally:
        if kind == "docker":
            env.cleanup()

    print("\n종료:", result)
    for message in agent.messages:
        print(f"\n[{message['role']}] {message.get('content')}")
        print("  actions:", message.get("extra", {}).get("actions"))
    return config, model, env, agent, result


if __name__ == "__main__":
    test("local", CLAUDE)