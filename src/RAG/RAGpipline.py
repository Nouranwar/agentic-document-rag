import numpy as np
from ..llm.BaseLLM import BaseLLMProvider
from ..logs.logs import logger



#tell the llm about thier roles
#Don't use information from your general knowledge. Use only the information that I give you as context
SYSTEM_PROMPT = (
    "You are a Agriculture assistant. Answer using only the provided context. "
    "If the answer isn't there, say so."
)


class RAGPipeline:
    """Retrieve with the provider's embeddings, answer with the provider's LLM."""

    def __init__(self, llm: BaseLLMProvider):
        self.llm = llm
        self.docs: list[str] = []
        self.doc_vecs: np.ndarray | None = None

    def index(self, docs: list[str]) -> np.ndarray:
        vectors = []
        for doc in docs:
            resp = self.llm.embed_safe(doc)
            if resp is None:
                raise RuntimeError(f"Embedding failed for document: {doc[:50]}")
            vectors.append(resp.embedding)

        self.docs = docs
        self.doc_vecs = np.array(vectors)
        return self.doc_vecs

    def embed_query(self, query: str) -> np.ndarray:
        resp = self.llm.embed_safe(query, is_query=True)
        if resp is None:
            raise RuntimeError("Query embedding failed")
        return np.array(resp.embedding)
    #finds the most relevant documents
    def retrieve(self, query: str, k: int = 3) -> list[tuple[str, float]]:
        if self.doc_vecs is None:
            raise RuntimeError("Call index() before retrieve().")
        #@ means matrix multiplication in NumPy.Because vectors are normalized, the dot product between two vectors corresponds to cosine similarity.
        q = self.embed_query(query)
        scores = self.doc_vecs @ q  # cosine similarity (vectors are normalized)
        top = np.argsort(-scores)[:k] # - score to make the reverse job of argsort as argsort is dorting in ascending order
        return [(self.docs[i], float(scores[i])) for i in top]

    #uses those documents as context and asks the LLM to answer

    def ask(self, question: str, k: int = 3) -> dict:
        # The documents that were retrieved because they're most similar to the user's question.
        hits = self.retrieve(question, k)
        context = "\n\n".join(f"[{i + 1}] {doc}" for i, (doc, _) in enumerate(hits))
        prompt = f"Context:\n{context}\n\nQuestion: {question}"

        resp = self.llm.generate_safe(prompt, system_prompt=SYSTEM_PROMPT)
        if resp is None:
            logger.error("LLM generation failed")
        return {
            "question": question,
            "retrieved": hits,
            "answer": resp.content if resp else None,
        }