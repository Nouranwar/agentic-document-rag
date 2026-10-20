import re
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


class RecursiveChunker(BaseChunker):
    SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

    def __init__(self, chunk_size: int, chunk_overlap: int, separators: list[str] | None = None):
        super().__init__(chunk_size, chunk_overlap)
        self.separators = separators or list(self.SEPARATORS)

    def _split(self, text: str, base: int, seps: list[str]) -> list[tuple[int, int]]:
        if not text.strip():
            return []
        if len(text) <= self.chunk_size:
            return [(base, base + len(text))]

        sep = next((s for s in seps if s in text), None)
        if sep is None:  # no separator left: hard-cut (last resort)
            step = max(self.chunk_size - self.chunk_overlap, 1)
            out = []
            for i in range(0, len(text), step):
                j = min(i + self.chunk_size, len(text))
                out.append((base + i, base + j))
                if j == len(text):
                    break
            return out

        rest = seps[seps.index(sep) + 1:]
        parts = re.split(f"({re.escape(sep)})", text)

        out: list[tuple[int, int]] = []
        buf_start = buf_end = None
        pos = 0
        for part in parts:
            if not part:
                continue
            start = base + pos
            pos += len(part)

            if buf_end is not None and (buf_end - buf_start) + len(part) <= self.chunk_size:
                buf_end = start + len(part)
                continue

            if buf_end is not None:
                out.append((buf_start, buf_end))
                buf_start = buf_end = None

            if len(part) <= self.chunk_size:
                buf_start, buf_end = start, start + len(part)
            else:                                    # one piece is still too big: go finer
                out.extend(self._split(part, start, rest))

        if buf_end is not None:
            out.append((buf_start, buf_end))
        return out

    def chunk(self, document: Document) -> list[DocumentChunk]:
        text = document.text
        if not text:
            return []

        pieces = self._split(text, 0, self.separators)
        chunks: list[DocumentChunk] = []
        for index, (start, end) in enumerate(pieces):
            if index > 0 and self.chunk_overlap > 0:
                start = max(pieces[index - 1][0], start - self.chunk_overlap)
                limit = start + 20
                while start > 0 and start < end and start < limit and not text[start - 1].isspace():
                    start += 1
            content = text[start:end].strip()
            if content:
                chunks.append(
                    DocumentChunk(
                        document_id=document.id,
                        content=content,
                        chunk_index=len(chunks),
                        start_char=start,
                        end_char=end,
                    )
                )
        return chunks