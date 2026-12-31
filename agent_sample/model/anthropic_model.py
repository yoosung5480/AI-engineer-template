from langchain_anthropic import ChatAnthropic

from agent_sample.model.base import Model


class AnthropicModel(Model):
    default_kwargs = Model.default_kwargs | {"max_tokens": 2048}

    def _create_client(self, kwargs):
        return ChatAnthropic(model=self.config.name, **kwargs)

    def _finish_reason(self, response):
        reason = response.response_metadata.get("stop_reason")
        return "length" if reason == "max_tokens" else reason