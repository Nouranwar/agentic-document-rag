# from langchain_ollama import ChatOllama
from abc import ABC, abstractmethod
from typing import Optional
from dataclasses import dataclass
from ..logs.logs import logger

MAX_PROMPT_LENGTH = 8000   # generation prompt = question + retrieved context
MAX_EMBED_LENGTH = 4000    # one chunk or one query


# normalizing the response from different LLM providers
@dataclass
class LLMResponse:
    content: str
    model: str
    provider: str
    raw: dict | None = None

@dataclass
class EmbeddingResponse:
    embedding: list[float]
    model: str
    provider: str
    raw: dict | None = None


# interface for LLM providers
class BaseLLMProvider(ABC):
    # interface for LLM providers, all providers must implement the methods defined in this class
    def __init__(self, embed_model_name: str,model_name: str, api_key: str | None = None,timeout: int = 120, **kwargs):
        self.embed_model_name = embed_model_name
        self.model_name = model_name
        self.api_key = api_key
        self.timeout = timeout
        self.extra_config = kwargs

    # health check 
    @abstractmethod
    def is_available(self) -> bool:
        pass

    # send the prompt, return a normalized LLMResponse
    @abstractmethod
    def generateText(self, prompt: str, system_prompt: str | None = None,
                 temperature: float = 0.2, max_tokens: int = 512) -> LLMResponse:
        pass
    
    @abstractmethod
    def embed(self, text: str) -> EmbeddingResponse:
        pass

# prompt validation
    @staticmethod
    def _validate_prompt(prompt: str) -> None:
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty")
        if len(prompt) > MAX_PROMPT_LENGTH:
            raise ValueError(f"Prompt exceeds {MAX_PROMPT_LENGTH} characters")


    # shared validation & error handling
    def generate_safe(self, prompt: str, **kwargs) -> LLMResponse | None:
        try:
            self._validate_prompt(prompt)
            return self.generateText(prompt, **kwargs)
        except Exception:
            logger.exception("[%s] generateText() failed", self.__class__.__name__)
            return None
    def embed_safe(self, embed: str, **kwargs) -> EmbeddingResponse | None:
        try:
            self._validate_prompt(embed)
            return self.embed(embed, **kwargs)
        except Exception:
            logger.exception("[%s] embed() failed", self.__class__.__name__)
            return None

    def embed_many(self, texts: list[str], **kwargs) -> list[EmbeddingResponse | None]:
        return [self.embed_safe(text, **kwargs) for text in texts]

    def get_langchain_model(self, tools: Optional[list] = None):
        """Returns a LangChain compatible model, optionally bound with tools."""
        raise NotImplementedError