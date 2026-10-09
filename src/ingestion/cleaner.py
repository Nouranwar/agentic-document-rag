import re
from abc import ABC, abstractmethod
from src.models import Document

class BaseCleaner(ABC):
    @abstractmethod
    def clean_text(self, text: str) -> str:
        pass

    def clean(self, document: Document) -> Document:
        document.text = self.clean_text(document.text)
        document.metadata["character_count"] = len(document.text)
        document.metadata["word_count"] = len(document.text.split())
        return document

class TextCleaner(BaseCleaner):
    def clean_text(self, text: str) -> str:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"[ \t]+", " ", text)
        text = "\n".join(line.strip() for line in text.split("\n"))
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()