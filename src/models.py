from dataclasses import dataclass, field
from datetime import datetime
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
    uploaded_at: datetime | None = None   # set by the database
    updated_at: datetime | None = None
    deleted_at: datetime | None = None

    @property
    def is_deleted(self) -> bool:
        return self.deleted_at is not None


@dataclass
class DocumentChunk:
    document_id: str
    content: str
    chunk_index: int
    start_char: int = 0
    end_char: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: str(uuid4()))
    created_at: datetime | None = None

@dataclass
class ProcessedDocument:
    document: Document
    chunks: list[DocumentChunk]

@dataclass
class AuditEntry:
    id: int
    entity_type: str
    entity_id: str
    action: str
    old_data: dict[str, Any] | None
    new_data: dict[str, Any] | None
    changed_at: datetime