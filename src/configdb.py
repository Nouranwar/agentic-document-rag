import os
from dataclasses import dataclass, field
from dotenv import load_dotenv
load_dotenv()
def _database_url() -> str:
    return os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5434/rag_db")


@dataclass(frozen=True)
class Settings:
    chunk_size: int = 1000
    chunk_overlap: int = 100
    database_url: str = field(default_factory=_database_url)

    def require_database_url(self) -> str:
        if not self.database_url:
            raise RuntimeError("DATABASE_URL is not set. Add it to your .env file.")
        return self.database_url

settings = Settings()