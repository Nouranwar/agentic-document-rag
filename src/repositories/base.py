from abc import ABC, abstractmethod
from src.models import Document, DocumentChunk, ProcessedDocument

class BaseDocumentRepository(ABC):
    @abstractmethod
    def save(self, processed: ProcessedDocument) -> None:
        pass

    @abstractmethod
    def get_document(self, document_id: str) -> Document | None:
        pass

    @abstractmethod
    def list_documents(self) -> list[Document]:
        pass

    @abstractmethod
    def get_chunks(self, document_id: str) -> list[DocumentChunk]:
        pass

    #returns true if document was deleted
    @abstractmethod
    def delete_document(self, document_id: str) -> bool:
        pass