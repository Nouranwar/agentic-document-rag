from abc import ABC, abstractmethod
from src.models import Document, DocumentChunk

class BaseChunker(ABC):
    def __init__(self, chunk_size: int, chunk_overlap: int):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than 0")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    @abstractmethod
    def chunk(self, document: Document) -> list[DocumentChunk]:
        pass


class FixedSizeChunker(BaseChunker):
    def chunk(self, document: Document) -> list[DocumentChunk]:
        text = document.text
        if not text:
            return []

        chunks: list[DocumentChunk] = []
        start = 0
        index = 0
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            content = text[start:end].strip()
            if content:
                chunks.append(
                    DocumentChunk(
                        document_id=document.id,
                        content=content,
                        chunk_index=index,
                        metadata={
                            "filename": document.filename,
                            "file_type": document.file_type,
                            "start_char": start,
                            "end_char": end,
                        },
                    )
                )
                index += 1
            if end == len(text):
                break
            start = end - self.chunk_overlap
        return chunks