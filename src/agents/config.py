from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AgentSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    generator_model: str = "qwen/qwen3.8-27b"
    fast_model: str = "llama-3.1-8b-instant"

    max_rewrites: int = 2
    max_regenerations: int = 1
    max_hops: int = 4
    recursion_limit: int = 25

    retrieval_k: int = 5
    rerank_candidates: int = 15
    grade_high: float = 0.7
    grade_low: float = 0.3

    enable_web: bool = False
