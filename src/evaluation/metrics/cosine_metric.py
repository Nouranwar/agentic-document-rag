import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from src.evaluation.metrics.base_metric import BaseMetric


class CosineSimilarityMetric(BaseMetric):

    name = "cosine_similarity"

    def __init__(self, embedding_provider) -> None:
        self._embedding_provider = embedding_provider

    def compute(self, reference: str, generated: str) -> dict[str, float]:
        # Generate embeddings
        ref_response = self._embedding_provider.embed_safe(reference)
        gen_response = self._embedding_provider.embed_safe(generated)

        if ref_response is None or gen_response is None:
            raise RuntimeError("Embedding generation failed.")

        ref_embedding = ref_response.embedding
        gen_embedding = gen_response.embedding

        if not ref_embedding or not gen_embedding:
            raise RuntimeError("An embedding vector is empty.")

        # Convert to 2D arrays
        ref_vec = np.asarray(ref_embedding, dtype=np.float32).reshape(1, -1)
        gen_vec = np.asarray(gen_embedding, dtype=np.float32).reshape(1, -1)

        if ref_vec.shape[1] != gen_vec.shape[1]:
            raise ValueError("Embedding dimensions do not match.")

        score = cosine_similarity(ref_vec, gen_vec)[0][0]

        return {"cosine_similarity": float(score)}
