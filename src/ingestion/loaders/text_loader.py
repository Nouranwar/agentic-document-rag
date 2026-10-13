from pathlib import Path
from src.ingestion.loaders.base import BaseLoader

class TextLoader(BaseLoader):
    extensions = (".txt", ".md")

    def extract_text(self, path: Path) -> str:
        return path.read_text(encoding="utf-8", errors="replace")