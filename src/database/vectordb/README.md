# VectorDB Integration Guide for RAG Chatbot

This guide explains how to connect the PostgreSQL Vector DB (`PGVectorProvider`) into the existing RAG pipeline (`src/RAG/RAGpipline.py`), replacing the temporary in-memory `numpy` search.

## 1. Overview
The Vector DB module is entirely synchronous and relies on the `Database` connection pool defined in `src.database.connection`. It uses the `pgvector` extension in PostgreSQL to perform exact semantic searches (Cosine Similarity).

**Key Components:**
- `VectorDBProviderFactory`: Creates the provider instance.
- `VectorDBInterface`: The abstract interface.
- `PGVectorProvider`: The actual logic implementation using `psycopg` and PostgreSQL.

---

## 2. Initialization & Setup
To use the Vector DB in the pipeline, you need to pass the `Database` connection instance to the factory.

```python
from src.database.connection import Database
from src.database.vectordb.VectorDBProviderFactory import VectorDBProviderFactory
from src.database.vectordb.VectorDBEnums import VectorDBEnums
from src.config import settings

# 1. Provide the config required by the factory
class VectorDBConfig:
    VECTOR_DB_DISTANCE_METHOD = "cosine"
    EMBEDDING_MODEL_SIZE = 1536 # Must match your LLM embedding size (e.g., Qwen)

# 2. Get the database instance
db = Database(dsn=settings.database_url)

# 3. Create the provider inside the connection context
with db:
    factory = VectorDBProviderFactory(config=VectorDBConfig(), db_client=db)
    provider = factory.create(VectorDBEnums.PGVECTOR.value)
    
    # 4. Initialize extension
    provider.connect()
```

---

## 3. Ingesting Documents (The `index` phase)
When processing and chunking a document, use `insert_many` to save the chunks and their vectors persistently.

```python
collection_name = "knowledge_base"

# Ensure collection exists before inserting
provider.create_collection(
    collection_name=collection_name, 
    embedding_size=VectorDBConfig.EMBEDDING_MODEL_SIZE, 
    do_reset=False
)

# Insert the chunks
provider.insert_many(
    collection_name=collection_name,
    texts=chunk_texts,         # list of strings
    vectors=chunk_embeddings,  # list of lists (floats)
    record_ids=chunk_ids,      # list of string IDs
    metadata=chunk_metadata    # optional list of dicts
)
```

---

## 4. Retrieving Context (The `retrieve` phase)
When a user asks a question, embed their question into a vector, and use `search_by_vector` to find the most relevant chunks to build the LLM context.

```python
# 1. Embed the user's question
query_vector = llm.embed_safe(user_question).embedding

# 2. Perform semantic search in Postgres
results = provider.search_by_vector(
    collection_name=collection_name,
    vector=query_vector,
    limit=3
)

# results is a List[RetrievedDocument]
for res in results:
    print(f"Text: {res.text}")
    print(f"Similarity Score: {res.score}")
```

---

## 5. Recommended Refactor for `src/RAG/RAGpipline.py`

You can directly update the `RAGPipeline` class to use the database instead of `np.ndarray`:

```python
class RAGPipeline:
    def __init__(self, llm: BaseLLMProvider, vector_db_provider):
        self.llm = llm
        self.db = vector_db_provider
        self.collection_name = "knowledge_base"

    # Replace the numpy list logic in index() with provider.insert_many()
    # ...

    def retrieve(self, query: str, k: int = 3) -> list[tuple[str, float]]:
        # 1. Embed user query
        q = self.embed_query(query)
        
        # 2. Search in VectorDB
        hits = self.db.search_by_vector(self.collection_name, q.tolist(), limit=k)
        
        # 3. Return formatted results for the ask() method
        return [(hit.text, hit.score) for hit in hits]
```
