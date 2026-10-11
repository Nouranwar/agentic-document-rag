from .providers import PGVectorProvider

class VectorDBProviderFactory:
    def __init__(self, embedding_size, db_client):
        self.embedding_size = embedding_size
        self.db_client = db_client

    def create(self,):
        return PGVectorProvider(
            db_client=self.db_client,
            default_vector_size=self.embedding_size
        )
        
