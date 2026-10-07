from .BaseLLM import BaseLLMProvider
from ..llm.llmProvider.Qwen import QwenProvider


class LLMFactory:
    _providers = {
        "qwen": QwenProvider,
    }

    @classmethod
    def create(cls, provider_name: str, **kwargs) -> BaseLLMProvider:
        name = provider_name.lower().strip()
        if name not in cls._providers:
            raise ValueError(
                f"Undefined LLM provider '{name}'. Available: {list(cls._providers)}"
            )
        return cls._providers[name](**kwargs)