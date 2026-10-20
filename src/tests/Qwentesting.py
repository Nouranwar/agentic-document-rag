import numpy as np
from dotenv import load_dotenv
from ..configdb import settings
from ..database.connection import Database
from ..database.vectordb.VectorDBEnums import PgVectorTableSchemeEnums as Col
from ..database.vectordb.VectorDBProviderFactory import VectorDBProviderFactory

from ..llm.llm_factory import LLMFactory
from ..RAG.RAGpipline import RAGPipeline
from ..RAG.query_rewriter import QueryRewritingLLM

load_dotenv()

np.set_printoptions(precision=4, suppress=True)
SHOW_FULL_VECTORS = False  # set True to print every value

# Must be the EXACT collection name your documents were ingested under.
COLLECTION = "documents_collection"
TOP_K = 3

Agriculture_PROMPT = (
    "You are a agriculture assistant. Answer using only the provided context. "
    "If the answer isn't there, say so."
)


def show_embedding(label: str, vec: np.ndarray) -> None:
    print(f"\n{label}")
    print(f"  dimension : {vec.shape[0]}")
    print(f"  norm      : {np.linalg.norm(vec):.4f}")
    if SHOW_FULL_VECTORS:
        print(f"  vector    : {vec}")
    else:
        print(f"  first 8   : {vec[:8]}")


def preview(text: str, n: int = 90) -> str:
    return " ".join(text.split())[:n]


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def get_field(hit, column: Col):
    """Read a table column from a hit: attribute first, then its metadata dict."""
    name = column.value
    value = getattr(hit, name, None)
    if value is None:
        meta = getattr(hit, "metadata", None)
        if isinstance(meta, dict):
            value = meta.get(name)
    return value


def run_question(pipeline: RAGPipeline, provider, question: str) -> None:
    # 1) embed ONLY the question (documents are already embedded in Postgres)
    print("\n=== QUERY EMBEDDING ===")
    q = pipeline.embed_query(question)
    show_embedding(preview(question), q)

    # 2) raw similarity search against the stored embeddings
    print(f"\n=== STORED CHUNKS FETCHED FROM POSTGRES (top {TOP_K}) ===")
    print(f"collection: {COLLECTION} | query embedding size: {q.shape[0]}")
    raw_hits = provider.search_by_vector(
        collection_name=COLLECTION, vector=q.tolist(), limit=TOP_K
    )
    if not isinstance(raw_hits, (list, tuple)) or not raw_hits:
        print(
            f"\n  search_by_vector returned {raw_hits!r}. Check the provider's log "
            f"output above, that '{COLLECTION}' is the real collection name, "
            f"and that the stored vectors have size {q.shape[0]}."
        )
        return

    for rank, h in enumerate(raw_hits, 1):
        print(
            f"\n  #{rank} db score {float(h.score):.4f} | "
            f"{Col.ID.value}={get_field(h, Col.ID)} | "
            f"{Col.FILE_NAME.value}={get_field(h, Col.FILE_NAME)} | "
            f"{Col.CHUNK_ID.value}={get_field(h, Col.CHUNK_ID)}"
        )
        print(f"     {Col.TEXT.value}: {preview(h.text)}")

        stored = get_field(h, Col.VECTOR)
        if stored is None:
            stored = getattr(h, "embedding", None)
        if stored is not None:
            stored = np.asarray(stored, dtype=float)
            show_embedding("     stored vector", stored)
            print(f"     cosine(query, stored) = {cosine(q, stored):.4f}  (should match db score)")
        else:
            print("     (search results don't include the stored vector)")

    missing = [
        c.value for c in (Col.CHUNK_ID, Col.FILE_NAME)
        if all(get_field(h, c) is None for h in raw_hits)
    ]
    if missing:
        print(f"\n  WARNING: {missing} not returned; add them to the provider's SELECT "
              f"and to RetrievedDocument.")

    # 3) pipeline retrieval = same search + feedback re-ranking
    print("\n=== PIPELINE RETRIEVAL (similarity + feedback re-ranking) ===")
    for text, score in pipeline.retrieve(question, k=TOP_K):
        print(f"  {score:.4f}  {preview(text, 100)}")

    # 4) full answer built from the retrieved chunks
    result = pipeline.ask(question, k=TOP_K)
    print("\n=== CONTEXT SENT TO THE LLM ===")
    for i, (doc, score) in enumerate(result["retrieved"], 1):
        print(f"  [{i}] {score:.4f}  {preview(doc, 100)}")

    print("\n=== ANSWER ===")
    print(result["answer"])


if __name__ == "__main__":
    llm = LLMFactory.create("qwen")  # reads GROQ_API_KEY / GROQ_MODEL from .env
    llm = QueryRewritingLLM(llm)
    print("Groq available:", llm.is_available())

    # Must equal the size of the vectors already stored in Postgres.
    embedding_size = len(llm.embed_safe("dimension probe").embedding)
    print("Query embedding size:", embedding_size)

    db = Database(dsn=settings.database_url)

    with db:
        factory = VectorDBProviderFactory(embedding_size=embedding_size, db_client=db)
        provider = factory.create()
        provider.connect()

        pipeline = RAGPipeline(
            llm,
            vector_db_provider=provider,
            collection_name=COLLECTION,
            system_prompt=Agriculture_PROMPT,
        )

        print("\nType your question (or 'exit' to quit).")
        while True:
            try:
                question = input("\nQuestion> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nBye.")
                break

            if not question:
                continue
            if question.lower() in {"exit", "quit", "q"}:
                print("Bye.")
                break

            try:
                run_question(pipeline, provider, question)
            except Exception as e:  # keep the session alive after a failed question
                print(f"\nError while answering: {e}")