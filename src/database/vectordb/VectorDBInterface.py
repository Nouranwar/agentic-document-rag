from abc import ABC, abstractmethod
from typing import List
from src.models import RetrievedDocument

class VectorDBInterface(ABC):

    @abstractmethod
    def connect(self):
        pass


    @abstractmethod
    def create_collection(self, collection_name: str, 
                                embedding_size: int,
                                do_reset: bool = False):
        pass

    @abstractmethod
    def insert_many(self, collection_name: str, texts: list = None, 
                          vectors: list = None, file_names: list = None, 
                          record_ids: list = None, batch_size: int = 50):
        pass

    @abstractmethod
    def delete_by_file_name(self, collection_name: str, file_name: str) -> int:
        pass

    @abstractmethod
    def search_by_vector(self, collection_name: str, vector: list, limit: int) -> List[RetrievedDocument]:
        pass