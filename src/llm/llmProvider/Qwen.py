import os
import re
import torch
from groq import Groq
from sentence_transformers import SentenceTransformer
from ..BaseLLM import BaseLLMProvider, EmbeddingResponse, LLMResponse
from ...logs.logs import logger


class QwenProvider(BaseLLMProvider):
    """Qwen on Groq for generation + Qwen3-Embedding (local) for embeddings."""

    def __init__(
        self,
        model_name: str | None = None,
        embed_model_name: str = "Qwen/Qwen3-Embedding-0.6B",
        api_key: str | None = None,
        timeout: int = 120,
        **kwargs,):
        super().__init__(
            embed_model_name=embed_model_name,
            model_name=model_name or os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b"),
            api_key=api_key or os.getenv("GROQ_API_KEY"),
            timeout=timeout,
            **kwargs,)
        if not self.api_key:
            raise ValueError("GROQ_API_KEY is not set")
        try:

            self.client = Groq(api_key=self.api_key, timeout=self.timeout)
            self._embedder: SentenceTransformer | None = None  # loaded on first use lazy loading
        except Exception as e:
            logger.exception("[QwenProvider] Failed to initialize Groq client: %s", e)
            raise

    @property
    def embedder(self) -> SentenceTransformer:
        # lazy load: the model is heavy, so only load it when embed() is called and save it in the memory
        if self._embedder is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self._embedder = SentenceTransformer(self.embed_model_name, device=device)
        return self._embedder

    def is_available(self) -> bool:
        try:
            self.client.models.list()
            return True
        except Exception:
            logger.exception("[QwenProvider] Groq is not reachable")
            return False

    def generateText(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> LLMResponse:
        messages = []
        if system_prompt:
            messages.append(
                {
                    #This is an instruction about how the LLM should behave.
                    "role": "system", 
                    "content": system_prompt
                }
            )
        messages.append(
            {
                "role": "user", 
                "content": prompt
            }
        )

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        text = response.choices[0].message.content or ""
        # remove Qwen's <think>...</think> block if the model returns one
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

        return LLMResponse(
            content=text,
            model=self.model_name,
            provider="qwen",
            #converts object to dictionary, so that it can be serialized to JSON(pydantic v2 validate the datatypes)
            raw=response.model_dump(),
        )

    def embed(self, text: str, is_query: bool = False) -> EmbeddingResponse:
        # Qwen3-Embedding is instruction-aware: queries use the "query" prompt
        # which tells the model that this text is a search query.
        extra = {"prompt_name": "query"} if is_query else {}
        vector = self.embedder.encode(
            text, normalize_embeddings=True, show_progress_bar=False, **extra
        )

        return EmbeddingResponse(
            embedding=vector.tolist(),
            model=self.embed_model_name,
            provider="qwen",
        )

    def embed_many(self, texts: list[str], batch_size: int = 32,
                   show_progress: bool = False) -> list[EmbeddingResponse | None]:
        if not texts:
            return []
        vectors = self.embedder.encode(
            list(texts),
            normalize_embeddings=True,
            batch_size=batch_size,
            show_progress_bar=show_progress,
        )
        return [
            EmbeddingResponse(
                embedding=vector.tolist(),
                model=self.embed_model_name,
                provider="qwen",
            )
            for vector in vectors
        ]
