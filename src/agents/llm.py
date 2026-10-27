import os
from typing import Literal

from langchain_groq import ChatGroq

from .config import AgentSettings


class LLMFactory:
    """Creates chat models per role."""

    def __init__(self, settings: AgentSettings, api_key: str | None = None):
        self._settings = settings
        self._api_key = api_key or os.getenv("GROQ_API_KEY")

    def create(self, role: Literal["generator", "fast"]):
        model = (
            self._settings.generator_model
            if role == "generator"
            else self._settings.fast_model
        )
        temperature = 0.2 if role == "generator" else 0.0
        return ChatGroq(
            model=model,
            api_key=self._api_key,
            temperature=temperature,
        )
