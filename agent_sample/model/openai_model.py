from langchain_openai import ChatOpenAI

from agent_sample.model.base import Model


class OpenAIModel(Model):
    def _create_client(self, kwargs):
        return ChatOpenAI(model=self.config.name, **kwargs)

    def _finish_reason(self, response):
        return response.response_metadata.get("finish_reason")