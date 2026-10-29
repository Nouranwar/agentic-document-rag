import os
from operator import attrgetter
import torch

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from sentence_transformers import CrossEncoder
from src.models import RetrievedDocument


class ChunkReranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-base", device: str | None = None):
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.model = CrossEncoder(model_name, device=device)
        if hasattr(self.model, "model") and hasattr(self.model.model, "to"):
            self.model.model.to(device)

    def rerank(self, query: str, documents: list, top_k: int = 5):
        if not documents:
            return []
        pairs = [[query, doc.text] for doc in documents]
        scores = self.model.predict(pairs, show_progress_bar=False)

        reranked = [
            RetrievedDocument(text=doc.text, score=round(float(score), 4))
            for doc, score in zip(documents, scores)
        ]
        reranked.sort(key=attrgetter("score"), reverse=True)
        return reranked[:top_k]
