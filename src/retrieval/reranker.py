from sentence_transformers import CrossEncoder
from operator import attrgetter
from src.models import RetrievedDocument


class ChunkReranker:

    def __init__(self, model_name: str = "BAAI/bge-reranker-base"):
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, documents: list, top_k: int = 5):

        pairs = []
        for doc in documents:
            pairs.append([query, doc.text])
        scores = self.model.predict(pairs)

        reranked = []
        for doc, score in zip(documents, scores):
            reranked.append(
                RetrievedDocument(text=doc.text, score=round(float(score), 4))
            )
        reranked.sort(key=attrgetter('score'), reverse=True)

        return reranked[:top_k]
