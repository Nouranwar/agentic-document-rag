import os
from dotenv import load_dotenv
from ..logs.logs import logger

load_dotenv()

REWRITE_SYSTEM_PROMPT = (
    "You rewrite a user question so it works better for semantic search over a document "
    "collection. Fix typos, expand abbreviations, resolve vague wording, and make it "
    "self-contained and keyword-rich. Keep the original meaning and language. "
    "Do NOT answer the question and do NOT add facts that are not in it. "
    "Reply with ONLY the rewritten question on a single line."
)


class QueryRewritingLLM:
    def __init__(self, llm, enabled: bool | None = None, cache_size: int = 256):
        self._llm = llm
        if enabled is None:
            enabled = os.getenv("QUERY_REWRITE", "true").lower() in ("1", "true", "yes")
        self.enabled = enabled
        self._cache_size = cache_size
        self._cache: dict[str, str] = {}

    def __getattr__(self, name):
        return getattr(self._llm, name)

    def embed_safe(self, text: str, **kwargs):
        if kwargs.get("is_query"):
            text = self.rewrite(text)
        return self._llm.embed_safe(text, **kwargs)

    def rewrite(self, query: str) -> str:
        query = query.strip()
        if not self.enabled or not query:
            return query
        if query in self._cache:
            return self._cache[query]

        resp = self._llm.generate_safe(
            query, system_prompt=REWRITE_SYSTEM_PROMPT, temperature=0.0, max_tokens=300
        )
        text = resp.content.strip().splitlines()[0].strip(" \"'") if resp and resp.content.strip() else ""
        if not text or len(text) > 3 * len(query) + 200:
            return query

        logger.info("[QueryRewriter] %r -> %r", query, text)
        if len(self._cache) >= self._cache_size:
            self._cache.pop(next(iter(self._cache)))
        self._cache[query] = text
        return text