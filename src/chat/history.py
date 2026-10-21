import uuid
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from src.database.connection import Database
from src.models import ChatMessage


class ChatHistoryStore:
    """Persists chat sessions and every user/assistant message in Postgres."""

    def __init__(self, db: Database):
        self.db = db

    # ---------- sessions ----------
    def create_session(self, title: str | None = None) -> str:
        session_id = str(uuid.uuid4())
        with self.db.connection() as conn:
            conn.execute(
                "INSERT INTO chat_sessions (id, title) VALUES (%s, %s)",
                (session_id, title),
            )
        return session_id

    def get_session(self, session_id: str) -> dict | None:
        with self.db.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute("SELECT * FROM chat_sessions WHERE id = %s", (session_id,))
            return cur.fetchone()

    def list_sessions(self, limit: int = 20) -> list[dict]:
        with self.db.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                "SELECT * FROM chat_sessions ORDER BY updated_at DESC LIMIT %s",
                (limit,),
            )
            return cur.fetchall()

    def _touch_session(self, conn, session_id: str) -> None:
        conn.execute(
            "UPDATE chat_sessions SET updated_at = now() WHERE id = %s", (session_id,)
        )

    # ---------- messages ----------
    def add_message(self, message: ChatMessage) -> ChatMessage:
        with self.db.connection() as conn:
            row = conn.execute(
                """
                INSERT INTO chat_messages
                    (session_id, role, content, rewritten_query, retrieved, metadata)
                VALUES (%s, %s, %s, %s, %s, %s)
                RETURNING id, created_at
                """,
                (
                    message.session_id,
                    message.role,
                    message.content,
                    message.rewritten_query,
                    Jsonb(message.retrieved),
                    Jsonb(message.metadata),
                ),
            ).fetchone()
            self._touch_session(conn, message.session_id)
        message.id, message.created_at = row
        return message

    def add_user_message(
        self,
        session_id: str,
        content: str,
        rewritten_query: str | None = None,
        metadata: dict | None = None,
    ) -> ChatMessage:
        return self.add_message(
            ChatMessage(
                session_id=session_id,
                role="user",
                content=content,
                rewritten_query=rewritten_query,
                metadata=metadata or {},
            )
        )

    def add_assistant_message(
        self,
        session_id: str,
        content: str,
        retrieved: list[dict] | None = None,
        metadata: dict | None = None,
    ) -> ChatMessage:
        return self.add_message(
            ChatMessage(
                session_id=session_id,
                role="assistant",
                content=content,
                retrieved=retrieved or [],
                metadata=metadata or {},
            )
        )

    @staticmethod
    def _to_message(row: dict) -> ChatMessage:
        return ChatMessage(
            id=row["id"],
            session_id=str(row["session_id"]),
            role=row["role"],
            content=row["content"],
            rewritten_query=row["rewritten_query"],
            retrieved=row["retrieved"],
            metadata=row["metadata"],
            created_at=row["created_at"],
        )

    def get_history(self, session_id: str, limit: int | None = None) -> list[ChatMessage]:
        """Full transcript, oldest first."""
        sql = "SELECT * FROM chat_messages WHERE session_id = %s ORDER BY id"
        params: tuple = (session_id,)
        if limit is not None:
            sql = (
                "SELECT * FROM ("
                "  SELECT * FROM chat_messages WHERE session_id = %s ORDER BY id DESC LIMIT %s"
                ") t ORDER BY id"
            )
            params = (session_id, limit)
        with self.db.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(sql, params)
            return [self._to_message(row) for row in cur.fetchall()]

    def get_recent_messages(self, session_id: str, limit: int = 3) -> list[ChatMessage]:
        """The LAST `limit` messages, oldest first - the context window for query rewriting."""
        with self.db.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT * FROM (
                    SELECT * FROM chat_messages
                    WHERE session_id = %s
                    ORDER BY id DESC LIMIT %s
                ) t ORDER BY id
                """,
                (session_id, limit),
            )
            return [self._to_message(row) for row in cur.fetchall()]
