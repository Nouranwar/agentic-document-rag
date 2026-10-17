import logging

from rank_bm25 import BM25Okapi
from nltk.stem import PorterStemmer
from src.models import RetrievedDocument

logger = logging.getLogger(__name__)
stemmer = PorterStemmer()

def tokenize(text: str) :
    """Split on spaces and hyphens, then stem each word."""
    if not text:
        return []
    words = text.lower().replace("-", " ").split()
    return [stemmer.stem(w) for w in words]


class BM25Retriever:

    def __init__(self, db_client=None, collection_name=None):
        self.db_client = db_client
        self.collection_name = collection_name
        self.chunks: list[str] = []
        self.bm25: BM25Okapi = None

        self.build_index_from_db()

    def build_index_from_db(self):

        with self.db_client.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(f"""
                    SELECT c.content AS text
                    FROM {self.collection_name} v
                    JOIN document_chunks c ON v.chunk_id = c.id
                    JOIN documents d ON c.document_id = d.id
                    WHERE d.deleted_at IS NULL
                """)
                rows = cur.fetchall()
                self.chunks = [row[0] for row in rows if row[0]]

        tokenized_corpus = [tokenize(text) for text in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def search(self, query: str, top_k: int = 5):
        try:
            if not self.bm25 or not self.chunks:
                return []
        except Exception as e:
            logger.error(f"Error in BM25Retriever.search: {e}")
            return []
        
        scores = self.bm25.get_scores(tokenize(query))

        scored_chunks = []
        for chunk, score in zip(self.chunks, scores):
            scored_chunks.append((chunk, score))

        scored_chunks.sort(key=lambda x: x[1], reverse=True)

        results = []
        for chunk, score in scored_chunks[:top_k]:
            results.append(
                RetrievedDocument(
                    text=chunk,
                    score=round(float(score), 4)
                )
            )

        return results