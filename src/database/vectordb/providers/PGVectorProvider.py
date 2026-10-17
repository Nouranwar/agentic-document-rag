from ..VectorDBInterface import VectorDBInterface
from ..VectorDBEnums import PgVectorTableSchemeEnums
import logging
from src.models import RetrievedDocument
from src.retrieval.bm25_retriever import BM25Retriever

class PGVectorProvider(VectorDBInterface):

    def __init__(self, db_client, default_vector_size: int = 786):
        
        self.db_client = db_client 
        self.default_vector_size = default_vector_size

        self.logger = logging.getLogger("uvicorn")

    def connect(self):

        with self.db_client.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.commit()

    def is_collection_existed(self, collection_name: str):
        with self.db_client.connection() as conn:
            with conn.cursor() as cur:
                cur.execute('SELECT 1 FROM pg_tables WHERE tablename = %s', (collection_name,))
                return cur.fetchone() is not None
            
    def delete_collection(self, collection_name: str):
        with self.db_client.connection() as conn:
            with conn.cursor() as cur:
                self.logger.info(f"Deleting collection: {collection_name}")
                cur.execute(f'DROP TABLE IF EXISTS {collection_name}')
            conn.commit()
        return True

    def create_collection(self, collection_name: str,
                                embedding_size: int,
                                do_reset: bool = True):
        if do_reset:
            self.delete_collection(collection_name=collection_name)

        if not self.is_collection_existed(collection_name=collection_name):
            self.logger.info(f"Creating collection: {collection_name}")
            with self.db_client.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        f'CREATE TABLE {collection_name} ('
                            f'{PgVectorTableSchemeEnums.ID.value} bigserial PRIMARY KEY, '
                            f'{PgVectorTableSchemeEnums.CHUNK_ID.value} UUID NOT NULL REFERENCES document_chunks(id) ON DELETE CASCADE, '
                            f'{PgVectorTableSchemeEnums.VECTOR.value} vector({embedding_size})'
                        ')'
                    )
                conn.commit()
            return True

        return False

    def insert_many(self, collection_name: str, texts: list = None,
                         vectors: list = None, file_names: list = None,
                         record_ids: list = None, batch_size: int = 50):
        
        if not self.is_collection_existed(collection_name=collection_name):
            self.logger.error(f"Can not insert new records to non-existed collection: {collection_name}")
            return False
        
        if len(vectors) != len(record_ids):
            self.logger.error(f"Invalid data items for collection: {collection_name}")
            return False
        
        with self.db_client.connection() as conn:
            with conn.cursor() as cur:
                for i in range(0, len(vectors), batch_size):
                    batch_vectors = vectors[i:i + batch_size]
                    batch_record_ids = record_ids[i:i + batch_size]

                    for _vector, _record_id in zip(batch_vectors, batch_record_ids):
                        # Cast list to string format recognized by pgvector '[1.0, 2.0, ...]'
                        vec_str = "[" + ",".join([str(v) for v in _vector]) + "]"
                        
                        cur.execute(f'''
                            INSERT INTO {collection_name} 
                            ({PgVectorTableSchemeEnums.CHUNK_ID.value}, 
                             {PgVectorTableSchemeEnums.VECTOR.value}) 
                            VALUES (%s, %s)
                        ''', (_record_id, vec_str))
            conn.commit()

        return True

    def delete_by_file_name(self, collection_name: str, file_name: str) -> int:

        if not self.is_collection_existed(collection_name=collection_name):
            self.logger.error(f"Can not delete records from a non-existed collection: {collection_name}")
            return 0

        with self.db_client.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(f'''
                    DELETE FROM {collection_name} v
                    USING document_chunks c, documents d
                    WHERE v.{PgVectorTableSchemeEnums.CHUNK_ID.value} = c.id
                      AND c.document_id = d.id
                      AND d.filename = %s
                ''', (file_name,))
                deleted = cur.rowcount
            conn.commit()

        self.logger.info(f"Deleted {deleted} chunks of '{file_name}' from {collection_name}")
        return deleted
    
    def search_by_vector(self, collection_name: str, vector: list, limit: int):
        if not self.is_collection_existed(collection_name=collection_name):
            self.logger.error(f"Can not search for records in a non-existed collection: {collection_name}")
            return False
        
        vec_str = "[" + ",".join([str(v) for v in vector]) + "]"
        
        with self.db_client.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(f'''
                    SELECT c.content as text, 
                           1 - (v.{PgVectorTableSchemeEnums.VECTOR.value} <=> %s::vector) as score
                    FROM {collection_name} v
                    JOIN document_chunks c ON v.{PgVectorTableSchemeEnums.CHUNK_ID.value} = c.id
                    JOIN documents d ON c.document_id = d.id
                    WHERE d.deleted_at IS NULL
                    ORDER BY score DESC 
                    LIMIT %s
                ''', (vec_str, limit))
                
                records = cur.fetchall()

                return [
                    RetrievedDocument(
                        text=record[0],
                        score=record[1]
                    )
                    for record in records
                ]

    def search_by_bm25(self, collection_name: str, query: str, limit: int = 5) :
        if not self.is_collection_existed(collection_name=collection_name):
            self.logger.error(f"Can not search in non-existed collection: {collection_name}")
            return []

        retriever = BM25Retriever(db_client=self.db_client, collection_name=collection_name)
        return retriever.search(query=query, top_k=limit)

    def hybrid_search(self, collection_name: str, query: str, vector: list, limit: int = 5, alpha: float = 0.5):

        vector_results = self.search_by_vector(collection_name=collection_name, vector=vector, limit=limit * 2)
        bm25_results = self.search_by_bm25(collection_name=collection_name, query=query, limit=limit * 2)


        scores = {}

        for rank, doc in enumerate(vector_results or [], start=1):
            chunk = doc.text
            scores[chunk] = scores.get(chunk, 0.0) + alpha * (1.0 / (60 + rank))

        for rank, doc in enumerate(bm25_results or [], start=1):
            chunk = doc.text
            scores[chunk] = scores.get(chunk, 0.0) + (1.0 - alpha) * (1.0 / (60 + rank))


        sorted_chunks = sorted(
            scores.items(),
            key=lambda chunk_score: chunk_score[1],
            reverse=True,
        )


        results = []
        for chunk, score in sorted_chunks[:limit]:
            results.append(
                RetrievedDocument(
                    text=chunk,
                    score=round(float(score), 4)
                )
            )

        return results


    hyprid_search = hybrid_search




