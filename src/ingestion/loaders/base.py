from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar
from src.models import Document
import hashlib

class BaseLoader(ABC):
    extensions: ClassVar[tuple[str, ...]] = ()

    @abstractmethod
    def extract_text(self, path: Path) -> str:
        pass

    def load(self, path: Path) -> Document:
        text = self.extract_text(path)
        extension = path.suffix.lower()
        return Document(
            filename=path.name,
            file_type=extension.lstrip("."),
            source_path=str(path),
            text=text,
            metadata={"file_size": path.stat().st_size, "extension": extension},
            content_hash=hashlib.sha256(path.read_bytes()).hexdigest(),
        )