import hashlib
import os
from dotenv import load_dotenv
from ..logs.logs import logger

load_dotenv()

REWRITE_SYSTEM_PROMPT = (
    "You rewrite a user question so it works better for semantic search over a document "
    "collection. Fix typos, expand abbreviations, resolve vague wording (using the recent "
    "conversation for context), and make it self-contained and keyword-rich. "
    "Keep the original meaning and language. "
    "Do NOT answer the question and do NOT add facts that are not in it. "
    "Reply with ONLY the rewritten question on a single line."
)


def _message_view(msg) -> dict:
    if isinstance(msg, dict):
        return {"role": msg.get("role", "user"), "content": msg.get("content", "")}
    return {"role": getattr(msg, "role", "user"), "content": getattr(msg, "content", "")}


class QueryRewritingLLM:
    def __init__(self, llm, enabled: bool | None = None, cache_size: int = 256,
                 context_messages: int = 3):
        self._llm = llm
        if enabled is None:
            enabled = os.getenv("QUERY_REWRITE", "true").lower() in ("1", "true", "yes")
        self.enabled = enabled
        self._cache_size = cache_size
        self._cache: dict[str, str] = {}
        self.context_messages = context_messages  # how many recent messages the LLM sees

    def embed_safe(self, text: str, **kwargs):
        if kwargs.get("is_query"):
            text = self.rewrite(text, history=kwargs.pop("history", None))
        return self._llm.embed_safe(text, **kwargs)

    @staticmethod
    def _build_prompt(query: str, history: list | None) -> str:
        if not history:
            return query
        lines = ["Recent conversation (use it only to understand the latest question):"]
        for msg in history:
            view = _message_view(msg)
            lines.append(f"{view['role']}: {view['content']}")
        lines.append("")
        lines.append(f"Latest question: {query}")
        lines.append("Rewrite ONLY the latest question, as a single self-contained search query.")
        return "\n".join(lines)

    @staticmethod
    def _cache_key(query: str, history: list | None) -> str:
        if not history:
            return query
        digest = hashlib.sha1()
        for msg in history:
            view = _message_view(msg)
            digest.update(f"{view['role']}:{view['content']}\n".encode("utf-8"))
        return f"{digest.hexdigest()[:12]}|{query}"

    @staticmethod
    def _looks_like_answer(query: str, rewrite: str) -> bool:
        """The model occasionally *answers* the question instead of rewriting it
        (long prose, no question mark). Detect that so we can fall back to the
        original query instead of searching with an answer."""
        if "?" in rewrite:
            return False
        return len(rewrite) > 1.5 * len(query) + 40

    def rewrite(self, query: str, history: list | None = None) -> str:
        query = query.strip()
        if not self.enabled or not query:
            return query
        context = history[-self.context_messages:] if history else None
        key = self._cache_key(query, context)
        if key in self._cache:
            return self._cache[key]

        resp = self._llm.generate_safe(
            self._build_prompt(query, context),
            system_prompt=REWRITE_SYSTEM_PROMPT, temperature=0.0, max_tokens=300
        )
        text = resp.content.strip().splitlines()[0].strip(" \"'") if resp and resp.content.strip() else ""
        if (not text
                or len(text) > 3 * len(query) + 200
                or self._looks_like_answer(query, text)):
            if text and self._looks_like_answer(query, text):
                logger.info("[QueryRewriter] rejected answer-like rewrite for %r", query)
            return query

        logger.info("[QueryRewriter] %r -> %r", query, text)
        if len(self._cache) >= self._cache_size:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = text
        return text
        