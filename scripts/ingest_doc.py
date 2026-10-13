import os
import sys
from dotenv import load_dotenv

# Allow imports from the project root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.database.connection import Database
from src.database.vectordb.VectorDBProviderFactory import VectorDBProviderFactory
from src.ingestion.pipeline import DocumentPipeline
from src.ingestion.loaders.factory import LoaderFactory
from src.ingestion.cleaner import TextCleaner
from src.ingestion.chunker import FixedSizeChunker
from src.llm.llm_factory import LLMFactory
from configdb import settings
from ..src.configdb import settings

DOCS_FOLDER = "docs"
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}
COLLECTION_NAME = "documents_collection"
EMBEDDING_SIZE = 1024  
DEFAULT_DB_URL = "postgresql://postgres:postgres@localhost:5434/rag_db"



def embed_chunks(llm, chunks):
    texts, vectors, ids = [], [], []
    for chunk in chunks:
        resp = llm.embed_safe(chunk.content)
        if resp and resp.embedding:
            texts.append(chunk.content)
            vectors.append(resp.embedding)
            ids.append(chunk.id)
    return texts, vectors, ids

<<<<<<< HEAD
    print("\n3. Connecting to VectorDB and inserting...")
    # Use the DB URL from settings (or fallback to your local one)
    db_url ="postgresql://postgres:postgres@localhost:5434/rag_db"
    db = Database(dsn=db_url)
    
=======

def main():
    load_dotenv()

    llm = LLMFactory.create("qwen")
    llm.api_key = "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"
    pipeline = DocumentPipeline(LoaderFactory(), TextCleaner(), FixedSizeChunker(500, 50))

    db = Database(dsn= DEFAULT_DB_URL)
>>>>>>> origin/yossuf
    with db:
        factory = VectorDBProviderFactory(embedding_size=EMBEDDING_SIZE, db_client=db)
        provider = factory.create()
        provider.connect()
        provider.create_collection(COLLECTION_NAME, embedding_size=EMBEDDING_SIZE)

        for filename in sorted(os.listdir(DOCS_FOLDER)):
            file_path = os.path.join(DOCS_FOLDER, filename)
            if not os.path.isfile(file_path):
                continue
            if os.path.splitext(filename)[1].lower() not in ALLOWED_EXTENSIONS:
                continue

            print(f"\nProcessing file: {filename}...")
            doc = pipeline.process(file_path)
            texts, vectors, ids = embed_chunks(llm, doc.chunks)

            if vectors:
                provider.insert_many(COLLECTION_NAME, texts, vectors,
                                     file_names=[filename] * len(texts), record_ids=ids)
                print(f"Inserted {len(vectors)} chunks into the database.")


if __name__ == "__main__":
    main()
