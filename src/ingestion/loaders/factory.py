from collections.abc import Iterable
from pathlib import Path

from src.ingestion.loaders.base import BaseLoader
from src.ingestion.loaders.docx_loader import DocxLoader
from src.ingestion.loaders.pdf_loader import PdfLoader
from src.ingestion.loaders.text_loader import TextLoader
from src.models import Document


class LoaderFactory:
    def __init__(self, loaders: Iterable[BaseLoader] | None = None):
        loaders = list(loaders) if loaders else [PdfLoader(), DocxLoader(), TextLoader()]
        self._by_extension: dict[str, BaseLoader] = {
            ext: loader for loader in loaders for ext in loader.extensions
        }

    @property
    def supported_extensions(self) -> set[str]:
        return set(self._by_extension)

    def get_loader(self, path: Path) -> BaseLoader:
        extension = path.suffix.lower()
        try:
            return self._by_extension[extension]
        except KeyError:
            raise ValueError(f"Unsupported file type: {extension}") from None

    def load(self, path: str | Path) -> Document:
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        if not file_path.is_file():
            raise ValueError(f"Path is not a file: {file_path}")
        return self.get_loader(file_path).load(file_path)