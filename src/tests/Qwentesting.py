import numpy as np
from dotenv import load_dotenv
from ..llm.llm_factory import LLMFactory
from ..RAG.RAGpipline import RAGPipeline

load_dotenv()

np.set_printoptions(precision=4, suppress=True)
SHOW_FULL_VECTORS = False  # set True to print every value (1024 numbers each)


def show_embedding(label: str, vec: np.ndarray) -> None:
    print(f"\n{label}")
    print(f"  dimension : {vec.shape[0]}")
    print(f"  norm      : {np.linalg.norm(vec):.4f}  (should be ~1.0)")
    if SHOW_FULL_VECTORS:
        print(f"  vector    : {vec}")
    else:
        print(f"  first 8   : {vec[:8]}")


if __name__ == "__main__":
    docs = [
        "The Oslo sofa is a 3-seater in grey fabric with oak legs.",
        "The Milo dining table seats six and is made of solid walnut.",
        "The Luna armchair has a velvet finish and comes in green or blue.",
    ]
    question = "Which piece would suit a small velvet reading corner?"

    llm = LLMFactory.create("qwen")  # reads GROQ_API_KEY / GROQ_MODEL from .env
    print("Groq available:", llm.is_available())

    pipeline = RAGPipeline(llm)

    # 1) embeddings of the documents
    print("\n=== DOCUMENT EMBEDDINGS ===")
    doc_vecs = pipeline.index(docs)
    for doc, vec in zip(docs, doc_vecs):
        show_embedding(doc, vec)

    # 2) embedding of the query
    print("\n=== QUERY EMBEDDING ===")
    show_embedding(question, pipeline.embed_query(question))

    # 3) retrieval + answer
    result = pipeline.ask(question)
    print("\n=== RETRIEVED (similarity scores) ===")
    for doc, score in result["retrieved"]:
        print(f"  {score:.4f}  {doc}")

    print("\n=== ANSWER ===")
    print(result["answer"])