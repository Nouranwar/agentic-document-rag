from abc import ABC, abstractmethod
from typing import List
from src.models import RetrievedDocument

class VectorDBInterface(ABC):

    @abstractmethod
    def connect(self):
        pass


    @abstractmethod
    def create_collection(self, collection_name: str | None = None,
                                embedding_size: int | None = None,
                                do_reset: bool = True):
        pass

    @abstractmethod
    def insert_many(self, collection_name: str | None = None, texts: list = None,
                          vectors: list = None, file_names: list = None,
                          record_ids: list = None, batch_size: int = 50):
        pass

    @abstractmethod
    def delete_by_file_name(self, file_name: str, collection_name: str | None = None) -> int:
        pass

    @abstractmethod
    def search_by_vector(self, collection_name: str | None = None, vector: list = None, limit: int = 5, filters: dict | None = None) -> List[RetrievedDocument]:
        pass

    @abstractmethod
    def search_by_bm25(self, query: str, limit: int = 5, collection_name: str | None = None) -> List[RetrievedDocument]:
        pass

    @abstractmethod
    def hybrid_search(self, query: str, vector: list, limit: int = 5, collection_name: str | None = None) -> List[RetrievedDocument]:
        pass