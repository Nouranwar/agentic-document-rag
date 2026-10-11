from pathlib import Path
from docx import Document as DocxDocument
from src.ingestion.loaders.base import BaseLoader

class DocxLoader(BaseLoader):
    extensions = frozenset({".docx"})
    def extract_text(self, path: Path) -> str:
        document = DocxDocument(path)
        paragraphs = [p.text for p in document.paragraphs if p.text.strip()]
        return "\n\n".join(paragraphs)