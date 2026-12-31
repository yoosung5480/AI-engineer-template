from agent_sample.model.anthropic_model import AnthropicModel
from agent_sample.model.base import Model
from agent_sample.model.openai_model import OpenAIModel

MODELS: dict[str, type[Model]] = {
    "anthropic": AnthropicModel,
    "openai": OpenAIModel,
}


def create_model(config: dict, tools: list[dict]) -> Model:
    """config의 provider로 Model을 고르고, 나머지 값은 그 Model의 설정으로 넘긴다"""
    config = dict(config)  # 원본 dict를 바꾸지 않도록 복사
    provider = config.pop("provider")
    if provider not in MODELS:
        raise ValueError(f"모르는 provider: {provider!r}. 가능한 값: {list(MODELS)}")
    return MODELS[provider](tools=tools, **config)