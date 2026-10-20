import os
import sys
from dotenv import load_dotenv

# Allow imports from the project root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.configdb import settings
from src.database.connection import Database
from src.database.vectordb.VectorDBProviderFactory import VectorDBProviderFactory
from src.repositories.postgres import PostgresDocumentRepository
from src.repositories.base import DuplicateDocumentError
from src.ingestion.pipeline import DocumentPipeline
from src.ingestion.loaders.factory import LoaderFactory
from src.ingestion.cleaner import TextCleaner
from src.ingestion.chunker import RecursiveChunker
from src.llm.llm_factory import LLMFactory

DOCS_FOLDER = "docs"
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}
COLLECTION_NAME = "documents_collection"
EMBEDDING_SIZE = 1024


def embed_chunks(llm, chunks):
    if not chunks:
        return [], [], []
    responses = llm.embed_many([chunk.content for chunk in chunks])
    texts, vectors, ids = [], [], []
    for chunk, resp in zip(chunks, responses):
        if resp and resp.embedding:
            texts.append(chunk.content)
            vectors.append(resp.embedding)
            ids.append(chunk.id)
    return texts, vectors, ids


def main():
    load_dotenv()

    llm = LLMFactory.create("qwen")
    chunker = RecursiveChunker(500, 50)
    pipeline = DocumentPipeline(LoaderFactory(), TextCleaner(), chunker)

    db = Database(dsn=settings.require_database_url())
    with db:
        repo = PostgresDocumentRepository(db)
        factory = VectorDBProviderFactory(embedding_size=EMBEDDING_SIZE, db_client=db)
        provider = factory.create()
        provider.connect()
        if provider.is_collection_existed(COLLECTION_NAME):
            print(f"NOTE: recreating '{COLLECTION_NAME}' - existing vectors are dropped "
                  f"and rebuilt. Do not interrupt this run mid-way, or the collection is "
                  f"left empty (just re-run it to fix that).")
        provider.create_collection(COLLECTION_NAME, embedding_size=EMBEDDING_SIZE)

        for filename in sorted(os.listdir(DOCS_FOLDER)):
            file_path = os.path.join(DOCS_FOLDER, filename)
            if not os.path.isfile(file_path):
                continue
            if os.path.splitext(filename)[1].lower() not in ALLOWED_EXTENSIONS:
                continue

            print(f"\nProcessing file: {filename}...")
            doc = pipeline.process(file_path)

            # 1. Save document and chunks to PostgreSQL (documents & document_chunks)
            try:
                repo.save(doc)
            except DuplicateDocumentError:
                row = repo._fetch_one(
                    "SELECT id FROM documents WHERE content_hash = %s AND deleted_at IS NULL",
                    (doc.document.content_hash,)
                )
                if row:
                    doc.chunks = repo.get_chunks(str(row["id"]))

            # 2. Embed chunks and save vectors to VectorDB (documents_collection)
            texts, vectors, ids = embed_chunks(llm, doc.chunks)

            if vectors:
                provider.insert_many(COLLECTION_NAME, texts, vectors,
                                     file_names=[filename] * len(texts), record_ids=ids)
                print(f"Inserted {len(vectors)} chunks into the database.")


if __name__ == "__main__":
    main()

