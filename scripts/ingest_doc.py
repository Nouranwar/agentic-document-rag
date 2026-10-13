import os
import sys
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# We need this to ensure imports work from the root directory
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.database.connection import Database
from src.database.vectordb.VectorDBProviderFactory import VectorDBProviderFactory
from src.database.vectordb.VectorDBEnums import VectorDBEnums
from src.ingestion.pipeline import DocumentPipeline
from src.ingestion.loaders.factory import LoaderFactory
from src.ingestion.cleaner import TextCleaner
from src.ingestion.chunker import FixedSizeChunker
from src.llm.llm_factory import LLMFactory
from configdb import settings
from ..src.configdb import settings

class VectorDBConfig:
    VECTOR_DB_DISTANCE_METHOD = "cosine"
    # Qwen text-embedding-v1 size is usually 1536
    EMBEDDING_MODEL_SIZE = 1536

def main(file_path):
    print(f"1. Loading and processing document: {file_path}")
    pipeline = DocumentPipeline(
        loader_factory=LoaderFactory(),
        cleaner=TextCleaner(),
        chunker=FixedSizeChunker(chunk_size=settings.chunk_size, overlap=settings.chunk_overlap)
    )
    
    try:
        processed_doc = pipeline.process(file_path)
    except Exception as e:
        print(f"Failed to process document: {e}")
        return

    print(f"   -> Found {len(processed_doc.chunks)} chunks.")

    print("\n2. Generating embeddings using LLM (Qwen)...")
    # Ensure you have your api key in .env (e.g. DASHSCOPE_API_KEY)
    llm = LLMFactory.create("qwen") 
    
    texts = []
    vectors = []
    chunk_ids = []
    
    for chunk in processed_doc.chunks:
        texts.append(chunk.content)
        chunk_ids.append(chunk.id)
        
        # Embed each chunk
        resp = llm.embed_safe(chunk.content)
        if resp and resp.embedding:
            vectors.append(resp.embedding)
        else:
            print(f"Warning: embedding failed for chunk {chunk.id}, using dummy vector for test.")
            vectors.append([0.1] * VectorDBConfig.EMBEDDING_MODEL_SIZE)
    
    if len(vectors) == 0:
        print("No vectors generated.")
        return

    print("\n3. Connecting to VectorDB and inserting...")
    # Use the DB URL from settings (or fallback to your local one)
    db_url ="postgresql://postgres:postgres@localhost:5434/rag_db"
    db = Database(dsn=db_url)
    
    with db:
        factory = VectorDBProviderFactory(config=VectorDBConfig(), db_client=db)
        provider = factory.create(VectorDBEnums.PGVECTOR.value)
        
        provider.connect()
        
        collection_name = "documents_collection"
        embedding_size = len(vectors[0])
        
        print(f"   -> Ensuring collection '{collection_name}' exists...")
        provider.create_collection(
            collection_name=collection_name, 
            embedding_size=embedding_size, 
            do_reset=False
        )
        
        print(f"   -> Inserting {len(vectors)} chunks into VectorDB...")
        provider.insert_many(
            collection_name=collection_name,
            texts=texts,
            vectors=vectors,
            record_ids=chunk_ids,
            batch_size=50
        )
        
    print("\n✅ Successfully ingested the document into VectorDB!")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python scripts/ingest_doc.py <path_to_file>")
        sys.exit(1)
        
    file_path = sys.argv[1]
    if not os.path.exists(file_path):
        print(f"Error: File '{file_path}' not found.")
        sys.exit(1)
        
    main(file_path)

