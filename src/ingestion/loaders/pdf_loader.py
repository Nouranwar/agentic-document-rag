from pathlib import Path
from pypdf import PdfReader
from src.ingestion.loaders.base import BaseLoader

class PdfLoader(BaseLoader):
    extensions = frozenset({".pdf"})
    def extract_text(self, path: Path) -> str:
        reader = PdfReader(path)
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages)