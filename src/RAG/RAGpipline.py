import uuid

from typing import Any
import numpy as np

from ..database.vectordb.VectorDBInterface import VectorDBInterface
from ..llm.BaseLLM import BaseLLMProvider
from ..logs.logs import logger
from .feedback import FeedbackStore, chunk_key

SYSTEM_PROMPT = (
    "You are an Agriculture assistant. Answer using only the provided context. "
    "If the answer isn't there, say so."
)


class RAGPipeline:
<<<<<<< HEAD
    """Embed the question, retrieve already-stored chunks from the vector DB,
    answer with the provider's LLM, and improve over time from user feedback.

    Documents are never embedded or inserted here: their embeddings already live
    in the database. Only the query is embedded, and it must be embedded with the
    same model that produced the stored vectors.
    """
=======
    """Retrieve with pgvector or in-memory vectors, answer with the provider's LLM,
    and improve over time from user feedback."""
>>>>>>> origin/yossuf

    def __init__(
        self,
        llm: BaseLLMProvider,
<<<<<<< HEAD
        vector_db_provider,
=======
        vector_db: VectorDBInterface,
>>>>>>> origin/yossuf
        collection_name: str = "documents_collection",
        feedback_store: FeedbackStore | None = None,
        feedback_weight: float = 0.05,  # how strongly feedback moves the ranking
        candidate_factor: int = 3,      # over-fetch so feedback can reorder candidates
    ):
        self.llm = llm
<<<<<<< HEAD
        self.db = vector_db_provider
        self.collection_name = collection_name
=======
        self.vector_db = vector_db
        self.collection_name = collection_name
        self.docs: list[str] = []
        self.keys: list[str] = []
        self.doc_vecs: np.ndarray | None = None
>>>>>>> origin/yossuf
        self.feedback_store = feedback_store or FeedbackStore()
        self.feedback_weight = feedback_weight
        self.candidate_factor = candidate_factor
        self._interactions: dict[str, dict] = {}

    def embed_query(self, query: str) -> np.ndarray:
        resp = self.llm.embed_safe(query, is_query=True)
        if resp is None:
            raise RuntimeError("Query embedding failed")
        return np.array(resp.embedding)

    # ---------- retrieval ----------
    def _fetch(self, q: np.ndarray, limit: int) -> list:
        hits = self.db.search_by_vector(
            collection_name=self.collection_name,
            vector=q.tolist(),
            limit=limit,
        )
        if not isinstance(hits, (list, tuple)):
            raise RuntimeError(
                f"search_by_vector returned {hits!r} for collection "
                f"'{self.collection_name}'. Likely causes: the collection name "
                f"doesn't match the one used at ingestion, or the query vector "
                f"size ({q.shape[0]}) differs from the stored vectors' size "
                "(different embedding model). See the provider's log output."
            )
        return list(hits)

    def _search(self, q: np.ndarray, k: int) -> list[tuple[str, float]]:
        hits = self._fetch(q, k * self.candidate_factor)

        # learn from feedback: boost chunks that satisfied similar questions,
        # push down chunks that led to unsatisfied answers
        adjustments = self.feedback_store.adjustments(q)
        scored = []
        for hit in hits:
            score = float(hit.score)
            adj = adjustments.get(chunk_key(hit.text)) if adjustments else None
            if adj is not None:
                score += self.feedback_weight * float(np.clip(adj, -1, 1))
            scored.append((hit.text, score))

        scored.sort(key=lambda x: -x[1])
        return scored[:k]

    def semantic_search(self, query: str) :

        query_vec = self.embed_query(query)
        
        retrieved_docs = self.vector_db.search_by_vector(
            collection_name=self.collection_name,
            vector=query_vec.tolist(),
            limit=3,
        )
        
        return [doc.text for doc in retrieved_docs]

    def retrieve(self, query: str, k: int = 3) -> list[tuple[str, float]]:
        return self._search(self.embed_query(query), k)

    # ---------- answering ----------
    def ask(self, question: str, k: int = 3, rejected: dict | None = None) -> dict:
        # 1. get the chunk texts from the database
        chunks = self.semantic_search(question)

        # 2. build the prompt
        context = "\n\n".join(f"[{i + 1}] {doc}" for i, doc in enumerate(chunks))
        prompt = f"Context:\n{context}\n\nQuestion: {question}"

        if rejected:  # retry after a negative rating
            prompt += f"\n\nThe user was NOT satisfied with this previous answer:\n{rejected['answer']}\n"
            if rejected.get("comment"):
                prompt += f"User comment: {rejected['comment']}\n"
            prompt += "Write an improved, more complete answer using only the context above."

        # 3. ask the LLM
        resp = self.llm.generate_safe(prompt, system_prompt=SYSTEM_PROMPT)
        if resp is None:
            logger.error("LLM generation failed")
        answer = resp.content if resp else None

        # 4. remember this interaction so the user can rate it later
        interaction_id = uuid.uuid4().hex[:8]
        self._interactions[interaction_id] = {
            "question": question,
            "answer": answer,
            "chunk_keys": [chunk_key(doc) for doc in chunks],
            "k": k,
        }
        return {
            "interaction_id": interaction_id,
            "question": question,
            "retrieved": chunks,
            "answer": answer,
        }

    # ---------- feedback ----------
    def give_feedback(self, interaction_id: str, satisfied: bool, comment: str | None = None) -> dict:
        i = self._interactions[interaction_id]
        return self.feedback_store.add(
            interaction_id=interaction_id,
            question=i["question"],
            question_vec=self.embed_query(i["question"]),
            answer=i["answer"],
            chunk_keys=i["chunk_keys"],
            satisfied=satisfied,
            comment=comment,
        )

    def retry(self, interaction_id: str, comment: str | None = None, extra_k: int = 2) -> dict:
        """Answer again after a negative rating: more context + the rejected answer as a hint."""
        i = self._interactions[interaction_id]
        return self.ask(
            i["question"],
            k=i["k"] + extra_k,
            rejected={"answer": i["answer"], "comment": comment},
        )