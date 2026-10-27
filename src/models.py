from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4
from pydantic import BaseModel
from typing import  Any

@dataclass
class Document:
    filename: str
    file_type: str
    source_path: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    content_hash: str = ""
    id: str = field(default_factory=lambda: str(uuid4()))
    uploaded_at: Any = None
    updated_at: Any = None
    deleted_at: Any = None

@dataclass
class DocumentChunk:
    document_id: str
    content: str
    chunk_index: int
    metadata: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: str(uuid4()))
    start_char: int = 0
    end_char: int = 0
    created_at: Any = None

@dataclass
class ProcessedDocument:
    document: Document
    chunks: list[DocumentChunk]

@dataclass
class ChatMessage:
    session_id: str
    role: str
    content: str
    id: int | None = None
    rewritten_query: str | None = None
    retrieved: list[dict] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: Any = None


@dataclass
class AuditEntry:
    id: int
    entity_type: str
    entity_id: str
    action: str
    old_data: Any = None
    new_data: Any = None
    changed_at: Any = None



class RetrievedDocument(BaseModel):
    text: str
    score: float

