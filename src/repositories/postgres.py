from psycopg.errors import UniqueViolation
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from src.database.connection import Database
from src.models import AuditEntry, Document, DocumentChunk, ProcessedDocument
from src.repositories.base import BaseDocumentRepository, DuplicateDocumentError

_COLS = "id, filename, file_type, source_path, content_hash, '' AS text, metadata, uploaded_at, updated_at, deleted_at"
_COLS_WITH_TEXT = _COLS.replace("'' AS text", "text")


class PostgresDocumentRepository(BaseDocumentRepository):
    def __init__(self, db: Database):
        self.db = db

    def _fetch_one(self, sql: str, params: tuple = ()) -> dict | None:
        with self.db.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(sql, params)
            return cur.fetchone()

    def _fetch_all(self, sql: str, params: tuple = ()) -> list[dict]:
        with self.db.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(sql, params)
            return cur.fetchall()

    def _execute(self, sql: str, params: tuple = ()) -> int:
        with self.db.connection() as conn:
            return conn.execute(sql, params).rowcount

    @staticmethod
    def _to_document(row: dict) -> Document:
        return Document(
            id=str(row["id"]),
            filename=row["filename"],
            file_type=row["file_type"],
            source_path=row["source_path"],
            content_hash=row["content_hash"],
            text=row["text"],
            metadata=row["metadata"],
            uploaded_at=row["uploaded_at"],
            updated_at=row["updated_at"],
            deleted_at=row["deleted_at"],
        )

    def save(self, processed: ProcessedDocument) -> None:
        doc = processed.document
        with self.db.connection() as conn:
            try:
                row = conn.execute(
                    """
                    INSERT INTO documents
                        (id, filename, file_type, source_path, content_hash, text, metadata)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    RETURNING uploaded_at, updated_at
                    """,
                    (doc.id, doc.filename, doc.file_type, doc.source_path,
                     doc.content_hash, doc.text, Jsonb(doc.metadata)),
                ).fetchone()
            except UniqueViolation:
                raise DuplicateDocumentError(
                    f"An active document with identical content already exists: {doc.filename}"
                ) from None
            doc.uploaded_at, doc.updated_at = row

            if processed.chunks:
                with conn.cursor() as cur:
                    cur.executemany(
                        """
                        INSERT INTO document_chunks
                            (id, document_id, chunk_index, content, start_char, end_char, metadata)
                        VALUES (%s, %s, %s, %s, %s, %s, %s)
                        """,
                        [(c.id, c.document_id, c.chunk_index, c.content,
                          c.start_char, c.end_char, Jsonb(c.metadata))
                         for c in processed.chunks],
                    )

    def get_document(self, document_id: str, include_deleted: bool = False) -> Document | None:
        sql = f"SELECT {_COLS_WITH_TEXT} FROM documents WHERE id = %s"
        if not include_deleted:
            sql += " AND deleted_at IS NULL"
        row = self._fetch_one(sql, (document_id,))
        return self._to_document(row) if row else None

    def list_documents(self, include_deleted: bool = False) -> list[Document]:
        sql = f"SELECT {_COLS} FROM documents"
        if not include_deleted:
            sql += " WHERE deleted_at IS NULL"
        sql += " ORDER BY uploaded_at DESC"
        return [self._to_document(r) for r in self._fetch_all(sql)]

    def get_chunks(self, document_id: str) -> list[DocumentChunk]:
        rows = self._fetch_all(
            """
            SELECT id, document_id, chunk_index, content, start_char, end_char, metadata, created_at
            FROM document_chunks
            WHERE document_id = %s ORDER BY chunk_index
            """,
            (document_id,),
        )
        return [
            DocumentChunk(
                id=str(r["id"]),
                document_id=str(r["document_id"]),
                chunk_index=r["chunk_index"],
                content=r["content"],
                start_char=r["start_char"],
                end_char=r["end_char"],
                metadata=r["metadata"],
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def update_document(
        self, document_id: str, *, filename: str | None = None, metadata: dict | None = None
    ) -> Document | None:
        row = self._fetch_one(
            f"""
            UPDATE documents
            SET filename = COALESCE(%s, filename),
                metadata = metadata || COALESCE(%s, '{{}}'::jsonb)
            WHERE id = %s AND deleted_at IS NULL
            RETURNING {_COLS}
            """,
            (filename, Jsonb(metadata) if metadata is not None else None, document_id),
        )
        return self._to_document(row) if row else None

    def soft_delete_document(self, document_id: str) -> bool:
        return self._execute(
            "UPDATE documents SET deleted_at = now() WHERE id = %s AND deleted_at IS NULL",
            (document_id,),
        ) > 0

    def restore_document(self, document_id: str) -> bool:
        try:
            return self._execute(
                "UPDATE documents SET deleted_at = NULL WHERE id = %s AND deleted_at IS NOT NULL",
                (document_id,),
            ) > 0
        except UniqueViolation:
            raise DuplicateDocumentError(
                "Cannot restore: an active document with identical content exists."
            ) from None

    def hard_delete_document(self, document_id: str) -> bool:
        return self._execute("DELETE FROM documents WHERE id = %s", (document_id,)) > 0

    def get_history(self, document_id: str) -> list[AuditEntry]:
        rows = self._fetch_all(
            """
            SELECT id, entity_type, entity_id, action, old_data, new_data, changed_at
            FROM audit_log
            WHERE entity_type = 'document' AND entity_id = %s
            ORDER BY changed_at DESC, id DESC
            """,
            (document_id,),
        )
        return [
            AuditEntry(
                id=r["id"],
                entity_type=r["entity_type"],
                entity_id=str(r["entity_id"]),
                action=r["action"],
                old_data=r["old_data"],
                new_data=r["new_data"],
                changed_at=r["changed_at"],
            )
            for r in rows
        ]