import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


class EvaluationConfig:
    # Paths
    DATASET_PATH: Path = PROJECT_ROOT / "docs" / "ai_llm_rag_qa.json"
    RESULTS_PATH: Path = PROJECT_ROOT / "src" / "evaluation" / "evaluation_results.json"

    # Database
    DATABASE_URL: str | None = os.getenv("DATABASE_URL")
    EMBEDDING_SIZE: int = 1024

    # RAG
    RETRIEVAL_K: int = 10

    # LLM
    LLM_MODEL: str = "qwen"

    # BERTScore
    BERTSCORE_LANG: str = "en"
