from ..VectorDBInterface import VectorDBInterface
from ..VectorDBEnums import PgVectorTableSchemeEnums
import json
import logging
from src.models import RetrievedDocument
from src.retrieval.bm25_retriever import BM25Retriever


class PGVectorProvider(VectorDBInterface):

    COLLECTION_NAME = "documents_collection"

    def __init__(self, db_client, default_vector_size: int = 786, collection_name: str = COLLECTION_NAME):

        self.db_client = db_client
        self.default_vector_size = default_vector_size
        self.collection_name = collection_name

        self.logger = logging.getLogger("uvicorn")

    def _table(self, collection_name: str | None = None) -> str:
        return collection_name or self.collection_name

    def connect(self):

        with self.db_client.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.commit()

    def is_collection_existed(self, collection_name: str | None = None):
        name = self._table(collection_name)
        with self.db_client.connection() as conn:
            with conn.cursor() as cur:
                cur.execute('SELECT 1 FROM pg_tables WHERE tablename = %s', (name,))
                return cur.fetchone() is not None

    def delete_collection(self, collection_name: str | None = None):
        name = self._table(collection_name)
        with self.db_client.connection() as conn:
            with conn.cursor() as cur:
                self.logger.info(f"Deleting collection: {name}")
                cur.execute(f'DROP TABLE IF EXISTS {name}')
            conn.commit()
        return True

    def create_collection(self, collection_name: str | None = None,
                          embedding_size: int | None = None, do_reset: bool = True):
        name = self._table(collection_name)
        embedding_size = embedding_size or self.default_vector_size

        if do_reset:
            self.delete_collection(name)

        if not self.is_collection_existed(name):
            self.logger.info(f"Creating collection: {name} (vector size {embedding_size})")
            with self.db_client.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        f'CREATE TABLE {name} ('
                            f'{PgVectorTableSchemeEnums.ID.value} bigserial PRIMARY KEY, '
                            f'{PgVectorTableSchemeEnums.CHUNK_ID.value} UUID NOT NULL REFERENCES document_chunks(id) ON DELETE CASCADE, '
                            f'{PgVectorTableSchemeEnums.VECTOR.value} vector({embedding_size})'
                        ')'
                    )
                conn.commit()
            return True

        return False

    def insert_many(self, collection_name: str | None = None, texts: list = None,
                         vectors: list = None, file_names: list = None,
                         record_ids: list = None, batch_size: int = 50):

        name = self._table(collection_name)

        if not self.is_collection_existed(name):
            self.logger.error(f"Can not insert new records to non-existed collection: {name}")
            return False

        if not vectors or not record_ids or len(vectors) != len(record_ids):
            self.logger.error(f"Invalid data items for collection: {name}")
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
                            INSERT INTO {name}
                            ({PgVectorTableSchemeEnums.CHUNK_ID.value},
                             {PgVectorTableSchemeEnums.VECTOR.value})
                            VALUES (%s, %s)
                        ''', (_record_id, vec_str))
            conn.commit()

        return True

    def delete_by_file_name(self, file_name: str, collection_name: str | None = None) -> int:
        name = self._table(collection_name)

        if not self.is_collection_existed(name):
            self.logger.error(f"Can not delete records from a non-existed collection: {name}")
            return 0

        with self.db_client.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(f'''
                    DELETE FROM {name} v
                    USING document_chunks c, documents d
                    WHERE v.{PgVectorTableSchemeEnums.CHUNK_ID.value} = c.id
                      AND c.document_id = d.id
                      AND d.filename = %s
                ''', (file_name,))
                deleted = cur.rowcount
            conn.commit()

        self.logger.info(f"Deleted {deleted} chunks of '{file_name}' from {name}")
        return deleted

    def search_by_vector(self, collection_name: str | None = None,
                         vector: list = None, limit: int = 5,
                         filters: dict | None = None):
        name = self._table(collection_name)

        if not self.is_collection_existed(name):
            self.logger.error(f"Can not search for records in non-existed collection: {name}")
            return False

        if not vector:
            return []

        vec_str = "[" + ",".join([str(v) for v in vector]) + "]"

        #metadata filter
        where = "d.deleted_at IS NULL"
        params: list = [vec_str]
        if filters:
            where += " AND c.metadata @> %s::jsonb"
            params.append(json.dumps(filters))
        params.append(limit)

        with self.db_client.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(f'''
                    SELECT c.content as text,
                           1 - (v.{PgVectorTableSchemeEnums.VECTOR.value} <=> %s::vector) as score
                    FROM {name} v
                    JOIN document_chunks c ON v.{PgVectorTableSchemeEnums.CHUNK_ID.value} = c.id
                    JOIN documents d ON c.document_id = d.id
                    WHERE {where}
                    ORDER BY score DESC
                    LIMIT %s
                ''', tuple(params))

                records = cur.fetchall()

                return [
                    RetrievedDocument(
                        text=record[0],
                        score=record[1]
                    )
                    for record in records
                ]

    def search_by_bm25(self, query: str, limit: int = 5, collection_name: str | None = None):
        name = self._table(collection_name)

        if not self.is_collection_existed(name):
            self.logger.error(f"Can not search in non-existed collection: {name}")
            return []

        retriever = BM25Retriever(db_client=self.db_client, collection_name=name)
        return retriever.search(query=query, top_k=limit)

    def rrf_merge(self, ranked_lists: list, limit: int = 5, k: int = 60):
        scores = {}

        for ranked_list in ranked_lists:
            for rank, doc in enumerate(ranked_list or [], start=1):
                scores[doc.text] = scores.get(doc.text, 0.0) + (1.0 / (k + rank))

        sorted_chunks = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        return [
            RetrievedDocument(text=chunk, score=round(float(score), 4))
            for chunk, score in sorted_chunks[:limit]
        ]

    def hybrid_search(self, query: str, vector: list, limit: int = 5,
                      collection_name: str | None = None):
        vector_results = self.search_by_vector(collection_name=collection_name,
                                               vector=vector, limit=limit * 2)
        bm25_results = self.search_by_bm25(query=query, limit=limit * 2,
                                           collection_name=collection_name)

        return self.rrf_merge([vector_results, bm25_results], limit=limit)

    hyprid_search = hybrid_search

    def search_and_rerank(self, query: str, vector: list, reranker=None, k: int = 5, candidates: int = 15,collection_name: str | None = None) -> list:
        hits = self.hybrid_search(query=query, vector=vector,
                                  limit=candidates, collection_name=collection_name)
        if not hits:
            return []
        if reranker is not None:
            return reranker.rerank(query=query, documents=hits, top_k=k)
        return hits[:k]




