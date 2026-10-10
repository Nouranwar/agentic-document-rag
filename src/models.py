from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

@dataclass
class Document:
    filename: str
    file_type: str
    source_path: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    content_hash: str = ""
    id: str = field(default_factory=lambda: str(uuid4()))

@dataclass
class DocumentChunk:
    document_id: str
    content: str
    chunk_index: int
    metadata: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: str(uuid4()))

@dataclass
class ProcessedDocument:
    document: Document
    chunks: list[DocumentChunk]
from pydantic import BaseModel
from typing import Optional, Dict, Any

class RetrievedDocument(BaseModel):
    text: str
    score: float
    metadata: Optional[Dict[str, Any]] = None

