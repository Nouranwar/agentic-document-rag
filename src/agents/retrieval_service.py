from langchain_core.tools import tool
from src.models import RetrievedDocument
from src.retrieval.reranker import ChunkReranker


def make_retrieval_tools(vector_db, llm, reranker=None):
    if reranker is None:
        reranker = ChunkReranker()

    @tool
    def search_documents(query: str, k: int = 5, candidates: int = 15):
        """Search documents using hybrid search + reranking."""
        emb = llm.embed_safe(query, is_query=True)
        if emb is None:
            raise RuntimeError("Query embedding failed")
        return vector_db.search_and_rerank(
            query=query,
            vector=emb.embedding,
            reranker=reranker,
            k=k,
            candidates=candidates,
        )

    @tool
    def search_multi_queries(queries: list[str], k: int = 5):
        """Search with multiple queries and return deduplicated top-k chunks."""
        seen = {}
        for q in queries:
            for doc in search_documents.func(q, k=k):
                if doc.text not in seen or doc.score > seen[doc.text].score:
                    seen[doc.text] = doc
        return sorted(seen.values(), key=lambda d: d.score, reverse=True)[:k]

    return [search_documents, search_multi_queries]
