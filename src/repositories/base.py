from abc import ABC, abstractmethod
from src.models import AuditEntry, Document, DocumentChunk, ProcessedDocument


class DuplicateDocumentError(Exception):
    pass


class BaseDocumentRepository(ABC):
    @abstractmethod
    def save(self, processed: ProcessedDocument) -> None:
        pass

    @abstractmethod
    def get_document(self, document_id: str, include_deleted: bool = False) -> Document | None:
        pass

    @abstractmethod
    def list_documents(self, include_deleted: bool = False) -> list[Document]:
        pass

    @abstractmethod
    def get_chunks(self, document_id: str) -> list[DocumentChunk]:
        pass

    @abstractmethod
    def update_document(
        self, document_id: str, *, filename: str | None = None, metadata: dict | None = None
    ) -> Document | None:
        pass
        
    # Delete / restore
    @abstractmethod
    def soft_delete_document(self, document_id: str) -> bool:
        pass
    @abstractmethod
    def restore_document(self, document_id: str) -> bool:
        pass

    @abstractmethod
    def hard_delete_document(self, document_id: str) -> bool:
        pass

    @abstractmethod
    def get_history(self, document_id: str) -> list[AuditEntry]:
        pass