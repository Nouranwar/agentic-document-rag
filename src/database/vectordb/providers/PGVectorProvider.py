from ..VectorDBInterface import VectorDBInterface
from ..VectorDBEnums import (DistanceMethodEnums, PgVectorTableSchemeEnums, 
                             PgVectorDistanceMethodEnums)
import logging
from typing import List
from src.models import RetrievedDocument
import json

class PGVectorProvider(VectorDBInterface):

    def __init__(self, db_client, default_vector_size: int = 786,
                       distance_method: str = None):
        
        self.db_client = db_client 
        self.default_vector_size = default_vector_size

        if distance_method == DistanceMethodEnums.COSINE.value:
            distance_method = PgVectorDistanceMethodEnums.COSINE.value
        elif distance_method == DistanceMethodEnums.DOT.value:
            distance_method = PgVectorDistanceMethodEnums.DOT.value

        self.pgvector_table_prefix = PgVectorTableSchemeEnums._PREFIX.value
        self.distance_method = distance_method

        self.logger = logging.getLogger("uvicorn")

    def connect(self):

        with self.db_client.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.commit()



    def is_collection_existed(self, collection_name: str) -> bool:
        with self.db_client.connection() as conn:
            with conn.cursor() as cur:
                cur.execute('SELECT 1 FROM pg_tables WHERE tablename = %s', (collection_name,))
                return cur.fetchone() is not None
            
    def delete_collection(self, collection_name: str):
        with self.db_client.connection() as conn:
            with conn.cursor() as cur:
                self.logger.info(f"Deleting collection: {collection_name}")
                # Safe to format table name if it's strictly alphanumeric/underscores
                cur.execute(f'DROP TABLE IF EXISTS {collection_name}')
            conn.commit()
        return True

    def create_collection(self, collection_name: str,
                                embedding_size: int,
                                do_reset: bool = False):
        if do_reset:
            self.delete_collection(collection_name=collection_name)

        if not self.is_collection_existed(collection_name=collection_name):
            self.logger.info(f"Creating collection: {collection_name}")
            with self.db_client.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        f'CREATE TABLE {collection_name} ('
                            f'{PgVectorTableSchemeEnums.ID.value} bigserial PRIMARY KEY,'
                            f'{PgVectorTableSchemeEnums.TEXT.value} text, '
                            f'{PgVectorTableSchemeEnums.VECTOR.value} vector({embedding_size}), '
                            f'{PgVectorTableSchemeEnums.METADATA.value} jsonb DEFAULT \'{{}}\', '
                            f'{PgVectorTableSchemeEnums.CHUNK_ID.value} varchar(255)'
                        ')'
                    )
                conn.commit()
            return True

        return False

    def insert_many(self, collection_name: str, texts: list,
                         vectors: list, metadata: list = None,
                         record_ids: list = None, batch_size: int = 50):
        
        if not self.is_collection_existed(collection_name=collection_name):
            self.logger.error(f"Can not insert new records to non-existed collection: {collection_name}")
            return False
        
        if len(vectors) != len(record_ids):
            self.logger.error(f"Invalid data items for collection: {collection_name}")
            return False
        
        if not metadata or len(metadata) == 0:
            metadata = [None] * len(texts)
        
        with self.db_client.connection() as conn:
            with conn.cursor() as cur:
                for i in range(0, len(texts), batch_size):
                    batch_texts = texts[i:i+batch_size]
                    batch_vectors = vectors[i:i + batch_size]
                    batch_metadata = metadata[i:i + batch_size]
                    batch_record_ids = record_ids[i:i + batch_size]

                    for _text, _vector, _metadata, _record_id in zip(batch_texts, batch_vectors, batch_metadata, batch_record_ids):
                        metadata_json = json.dumps(_metadata, ensure_ascii=False) if _metadata is not None else "{}"
                        # Cast list to string format recognized by pgvector '[1.0, 2.0, ...]'
                        vec_str = "[" + ",".join([str(v) for v in _vector]) + "]"
                        
                        cur.execute(f'''
                            INSERT INTO {collection_name} 
                            ({PgVectorTableSchemeEnums.TEXT.value}, 
                             {PgVectorTableSchemeEnums.VECTOR.value}, 
                             {PgVectorTableSchemeEnums.METADATA.value}, 
                             {PgVectorTableSchemeEnums.CHUNK_ID.value}) 
                            VALUES (%s, %s, %s, %s)
                        ''', (_text, vec_str, metadata_json, _record_id))
            conn.commit()

        return True
    
    def search_by_vector(self, collection_name: str, vector: list, limit: int):
        if not self.is_collection_existed(collection_name=collection_name):
            self.logger.error(f"Can not search for records in a non-existed collection: {collection_name}")
            return False
        
        vec_str = "[" + ",".join([str(v) for v in vector]) + "]"
        
        with self.db_client.connection() as conn:
            with conn.cursor() as cur:
                # Using the <=> operator for cosine distance. 1 - distance = similarity score
                cur.execute(f'''
                    SELECT {PgVectorTableSchemeEnums.TEXT.value} as text, 
                           1 - ({PgVectorTableSchemeEnums.VECTOR.value} <=> %s::vector) as score
                    FROM {collection_name}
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
