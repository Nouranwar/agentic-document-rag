import uuid
import numpy as np

from ..database.vectordb.VectorDBInterface import VectorDBInterface
from ..llm.BaseLLM import BaseLLMProvider
from ..logs.logs import logger
from .feedback import FeedbackStore, chunk_key
from .query_rewriter import _message_view

SYSTEM_PROMPT = (
    "You are a History of Artificial Intelligence assistant. Answer using only the provided context. "
    "If the answer isn't there, say so."
)


class RAGPipeline:
    """Embed the question, retrieve already-stored chunks from the vector DB,
    answer with the provider's LLM, and improve over time from user feedback.

    Documents are never embedded or inserted here: their embeddings already live
    in the database. Only the query is embedded, and it must be embedded with the
    same model that produced the stored vectors.
    """

    def __init__(
        self,
        llm: BaseLLMProvider,
        vector_db_provider: VectorDBInterface,
        collection_name: str = "documents_collection",
        feedback_store: FeedbackStore | None = None,
        feedback_weight: float = 0.05,  # how strongly feedback moves the ranking
        candidate_factor: int = 3,      # over-fetch so feedback can reorder candidates
        system_prompt: str = SYSTEM_PROMPT,
        min_score: float = 0.35,        # drop hits below this cosine similarity
    ):
        self.llm = llm
        self.vector_db = vector_db_provider
        self.collection_name = collection_name
        self.feedback_store = feedback_store or FeedbackStore()
        self.feedback_weight = feedback_weight
        self.candidate_factor = candidate_factor
        self.system_prompt = system_prompt
        self.min_score = min_score
        self._interactions: dict[str, dict] = {}

    def embed_query(self, query: str) -> np.ndarray:
        resp = self.llm.embed_safe(query, is_query=True)
        if resp is None:
            raise RuntimeError("Query embedding failed")
        return np.array(resp.embedding)

    # ---------- retrieval ----------
    def _fetch(self, q: np.ndarray, limit: int, filters: dict | None = None) -> list:
        kwargs = dict(
            collection_name=self.collection_name,
            vector=q.tolist(),
            limit=limit,
        )
        if filters:  # only passed when used, so providers without filter support still work
            kwargs["filters"] = filters

        hits = self.vector_db.search_by_vector(**kwargs)
        if not isinstance(hits, (list, tuple)):
            raise RuntimeError(
                f"search_by_vector returned {hits!r} for collection "
                f"'{self.collection_name}'. Likely causes: the collection name "
                f"doesn't match the one used at ingestion, or the query vector "
                f"size ({q.shape[0]}) differs from the stored vectors' size "
                "(different embedding model). See the provider's log output."
            )
        return list(hits)

    def _rank(self, q: np.ndarray, k: int, filters: dict | None = None) -> list[tuple]:
        """Return the top-k (hit, score) pairs after feedback re-ranking."""
        hits = self._fetch(q, k * self.candidate_factor, filters)

        # boost chunks that satisfied similar questions, push down the ones that didn't
        adjustments = self.feedback_store.adjustments(q)
        scored = []
        for hit in hits:
            score = float(hit.score)
            adj = adjustments.get(chunk_key(hit.text)) if adjustments else None
            if adj is not None:
                score += self.feedback_weight * float(np.clip(adj, -1, 1))
            scored.append((hit, score))

        scored.sort(key=lambda x: -x[1])
        if self.min_score:
            scored = [pair for pair in scored if pair[1] >= self.min_score]
        return scored[:k]

    def retrieve(self, query: str, k: int = 3, filters: dict | None = None) -> list[tuple[str, float]]:
        ranked = self._rank(self.embed_query(query), k, filters)
        return [(hit.text, score) for hit, score in ranked]

    def semantic_search(self, query: str, k: int = 3, filters: dict | None = None) -> list[str]:
        """Kept for compatibility: just the chunk texts."""
        return [text for text, _ in self.retrieve(query, k, filters)]

    # ---------- answering ----------
    def ask(self, question: str, k: int = 3, filters: dict | None = None,
            rejected: dict | None = None, history: list | None = None) -> dict:
        # 1. retrieve from the DB with feedback re-ranking
        ranked = self._rank(self.embed_query(question), k, filters)

        # 2. build the prompt, labelling each chunk with its source when available
        parts = []
        for i, (hit, _) in enumerate(ranked, 1):
            source = getattr(hit, "file_name", None)
            label = f"[{i}] ({source})" if source else f"[{i}]"
            parts.append(f"{label} {hit.text}")
        context = "\n\n".join(parts)
        if ranked:
            prompt = f"Context:\n{context}\n\n"
        else:
            prompt = (
                "Context:\n"
                "(No relevant context was found in the document collection.)\n\n"
            )
        if history:
            lines = ["Recent conversation:"]
            for msg in history:
                view = _message_view(msg)
                lines.append(f"{view['role']}: {view['content']}")
            prompt += "\n".join(lines) + "\n\n"
        prompt += f"Question: {question}"

        if rejected:  # retry after a negative rating
            prompt += f"\n\nThe user was NOT satisfied with this previous answer:\n{rejected['answer']}\n"
            if rejected.get("comment"):
                prompt += f"User comment: {rejected['comment']}\n"
            prompt += "Write an improved, more complete answer using only the context above."

        # 3. ask the LLM
        resp = self.llm.generate_safe(prompt, system_prompt=self.system_prompt)
        if resp is None:
            logger.error("LLM generation failed")
        answer = resp.content if resp else None

        # 4. remember this interaction so the user can rate it later
        interaction_id = uuid.uuid4().hex[:8]
        self._interactions[interaction_id] = {
            "question": question,
            "answer": answer,
            "chunk_keys": [chunk_key(hit.text) for hit, _ in ranked],
            "k": k,
            "filters": filters,
            "history": history,
        }
        return {
            "interaction_id": interaction_id,
            "question": question,
            "retrieved": [(hit.text, score) for hit, score in ranked],  # (text, score), as the test expects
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
            filters=i.get("filters"),
            rejected={"answer": i["answer"], "comment": comment},
            history=i.get("history"),
        )