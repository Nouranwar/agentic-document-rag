from ..VectorDBInterface import VectorDBInterface
from ..VectorDBEnums import PgVectorTableSchemeEnums
import logging
from src.models import RetrievedDocument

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
                            f'{PgVectorTableSchemeEnums.ID.value} bigserial PRIMARY KEY,'
                            f'{PgVectorTableSchemeEnums.TEXT.value} text, '
                            f'{PgVectorTableSchemeEnums.VECTOR.value} vector({embedding_size}), '
                            f'{PgVectorTableSchemeEnums.FILE_NAME.value} varchar(512), '
                            f'{PgVectorTableSchemeEnums.CHUNK_ID.value} varchar(255)'
                        ')'
                    )
                conn.commit()
            return True

        return False

    def insert_one(self, collection_name: str, text: str, vector: list,
                            metadata: dict = None, 
                            record_id: str = None):
            
            if not self.is_collection_existed(collection_name):
                self.logger.error(f"Can not insert new record to non-existed collection: {collection_name}")
                return False
            
            try:
                _ = self.client.upload_records(
                    collection_name=collection_name,
                    records=[
                        models.Record(
                            id=[record_id],
                            vector=vector,
                            payload={
                                "text": text, "metadata": metadata
                            }
                        )
                    ]
                )
            except Exception as e:
                self.logger.error(f"Error while inserting batch: {e}")
                return False

            return True

    def insert_many(self, collection_name: str, texts: list,
                         vectors: list, file_names: list = None,
                         record_ids: list = None, batch_size: int = 50):
        
        if not self.is_collection_existed(collection_name=collection_name):
            self.logger.error(f"Can not insert new records to non-existed collection: {collection_name}")
            return False
        
        if len(vectors) != len(record_ids):
            self.logger.error(f"Invalid data items for collection: {collection_name}")
            return False
        
        if not file_names or len(file_names) == 0:
            file_names = [None] * len(texts)
        
        with self.db_client.connection() as conn:
            with conn.cursor() as cur:
                for i in range(0, len(texts), batch_size):
                    batch_texts = texts[i:i+batch_size]
                    batch_vectors = vectors[i:i + batch_size]
                    batch_file_names = file_names[i:i + batch_size]
                    batch_record_ids = record_ids[i:i + batch_size]

                    for _text, _vector, _file_name, _record_id in zip(batch_texts, batch_vectors, batch_file_names, batch_record_ids):
                        # Cast list to string format recognized by pgvector '[1.0, 2.0, ...]'
                        vec_str = "[" + ",".join([str(v) for v in _vector]) + "]"
                        
                        cur.execute(f'''
                            INSERT INTO {collection_name} 
                            ({PgVectorTableSchemeEnums.TEXT.value}, 
                             {PgVectorTableSchemeEnums.VECTOR.value}, 
                             {PgVectorTableSchemeEnums.FILE_NAME.value}, 
                             {PgVectorTableSchemeEnums.CHUNK_ID.value}) 
                            VALUES (%s, %s, %s, %s)
                        ''', (_text, vec_str, _file_name, _record_id))
            conn.commit()

        return True

    def delete_by_file_name(self, collection_name: str, file_name: str) -> int:

        if not self.is_collection_existed(collection_name=collection_name):
            self.logger.error(f"Can not delete records from a non-existed collection: {collection_name}")
            return 0

        with self.db_client.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f'DELETE FROM {collection_name} '
                    f'WHERE {PgVectorTableSchemeEnums.FILE_NAME.value} = %s',
                    (file_name,)
                )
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

