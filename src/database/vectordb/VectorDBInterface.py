from abc import ABC, abstractmethod
from typing import List
from src.models import RetrievedDocument

class VectorDBInterface(ABC):

    @abstractmethod
    def connect(self):
        pass


    @abstractmethod
    def create_collection(self, embedding_size: int,
                                do_reset: bool = False):
        pass

    @abstractmethod
    def insert_many(self, texts: list = None, 
                          vectors: list = None, file_names: list = None, 
                          record_ids: list = None, batch_size: int = 50):
        pass

    @abstractmethod
    def delete_by_file_name(self, file_name: str) -> int:
        pass

    @abstractmethod
    def search_by_vector(self, vector: list, limit: int) -> List[RetrievedDocument]:
        pass

    @abstractmethod
    def search_by_bm25(self, query: str, limit: int = 5) -> List[RetrievedDocument]:
        pass

    @abstractmethod
    def hybrid_search(self, query: str, vector: list, limit: int = 5) -> List[RetrievedDocument]:
        pass