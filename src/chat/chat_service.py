from ..RAG.RAGpipline import RAGPipeline
from ..RAG.query_rewriter import QueryRewritingLLM
from ..logs.logs import logger
from .history import ChatHistoryStore


class ChatService:
    """The layer between the chatbot UI and the RAG pipeline.

    For every turn it:
      1. loads the last messages of the session from Postgres,
      2. rewrites the incoming question with an LLM that sees that recent context,
      3. saves the user message (original + rewritten query),
      4. answers through RAGPipeline.ask(),
      5. saves the assistant response together with the retrieved chunks.

    Pass the RAW llm to RAGPipeline (not the QueryRewritingLLM wrapper), otherwise
    the query would be rewritten twice - here (with conversation context) and again
    inside embed_safe().
    """

    def __init__(
        self,
        rag: RAGPipeline,
        history: ChatHistoryStore,
        rewriter: QueryRewritingLLM | None = None,
        context_messages: int = 3,   # last N messages given to the rewriter LLM
    ):
        self.rag = rag
        self.history = history
        self.rewriter = rewriter
        self.context_messages = context_messages

    def chat(
        self,
        question: str,
        session_id: str | None = None,
        k: int = 3,
        filters: dict | None = None,
    ) -> dict:
        question = question.strip()
        if not question:
            raise ValueError("Question cannot be empty")

        if session_id is None or self.history.get_session(session_id) is None:
            session_id = self.history.create_session(title=question[:80])

        # 1. recent conversation -> context-aware query rewriting
        recent = self.history.get_recent_messages(session_id, limit=self.context_messages)
        rewritten = (
            self.rewriter.rewrite(question, history=recent) if self.rewriter else question
        )

        # 2. persist the user message (original + what will actually be searched)
        self.history.add_user_message(
            session_id, question, rewritten_query=rewritten
        )

        # 3. retrieve + answer (the question is already rewritten, so no second rewrite);
        #    the recent conversation also goes to the answering LLM so follow-ups make sense
        result = self.rag.ask(rewritten, k=k, filters=filters, history=recent)

        # 4. persist the LLM response with the chunks it was built from
        self.history.add_assistant_message(
            session_id,
            result["answer"] or "",
            retrieved=[
                {"text": text, "score": float(score)}
                for text, score in result["retrieved"]
            ],
            metadata={
                "interaction_id": result["interaction_id"],
                "original_question": question,
                "rewritten_query": rewritten,
            },
        )
        logger.info(
            "[ChatService] session=%s %r -> %r", session_id[:8], question, rewritten
        )

        return {
            "session_id": session_id,
            "question": question,
            "rewritten_question": rewritten,
            "retrieved": result["retrieved"],
            "answer": result["answer"],
            "interaction_id": result["interaction_id"],
        }

    def get_history(self, session_id: str, limit: int | None = None) -> list[dict]:
        """The stored transcript of a session as plain dicts (for display)."""
        return [
            {
                "role": m.role,
                "content": m.content,
                "rewritten_query": m.rewritten_query,
                "created_at": m.created_at,
            }
            for m in self.history.get_history(session_id, limit)
        ]
