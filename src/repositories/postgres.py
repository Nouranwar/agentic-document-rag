from psycopg import errors
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from src.database.connection import Database
from src.models import Document, DocumentChunk, ProcessedDocument
from src.repositories.base import BaseDocumentRepository, DuplicateDocumentError


class PostgresDocumentRepository(BaseDocumentRepository):
    def __init__(self, db: Database):
        self.db = db

    def save(self, processed: ProcessedDocument) -> None:
        doc = processed.document
        with self.db.connection() as conn:
            try:
                conn.execute(
                    """
                    INSERT INTO documents
                    (id, filename, file_type, source_path, content_hash, text, metadata)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        doc.id,
                        doc.filename,
                        doc.file_type,
                        doc.source_path,
                        doc.content_hash,
                        doc.text,
                        Jsonb(doc.metadata),
                    ),
                )
            except errors.UniqueViolation:
                raise DuplicateDocumentError(
                    f"Document already exists: {doc.filename}"
                ) from None

            for chunk in processed.chunks:
                conn.execute(
                    """
                    INSERT INTO document_chunks
                    (id, document_id, chunk_index, content, metadata)
                    VALUES (%s, %s, %s, %s, %s)
                    """,
                    (
                        chunk.id,
                        chunk.document_id,
                        chunk.chunk_index,
                        chunk.content,
                        Jsonb(chunk.metadata),
                    ),
                )

    def get_document(self, document_id: str) -> Document | None:
        with self.db.connection() as conn:
            row = conn.execute(
                """
                SELECT id, filename, file_type, source_path,
                       content_hash, text, metadata
                FROM documents
                WHERE id = %s
                """,
                (document_id,),
            ).fetchone()

        if not row:
            return None

        return Document(
            id=str(row["id"]),
            filename=row["filename"],
            file_type=row["file_type"],
            source_path=row["source_path"],
            content_hash=row["content_hash"],
            text=row["text"],
            metadata=row["metadata"],
        )

    def list_documents(self) -> list[Document]:
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT id, filename, file_type, source_path,
                       content_hash, text, metadata
                FROM documents
                ORDER BY created_at DESC
                """
            ).fetchall()

        return [
            Document(
                id=str(row["id"]),
                filename=row["filename"],
                file_type=row["file_type"],
                source_path=row["source_path"],
                content_hash=row["content_hash"],
                text=row["text"],
                metadata=row["metadata"],
            )
            for row in rows
        ]

    def get_chunks(self, document_id: str) -> list[DocumentChunk]:
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT id, document_id, chunk_index, content, metadata
                FROM document_chunks
                WHERE document_id = %s
                ORDER BY chunk_index
                """,
                (document_id,),
            ).fetchall()

        return [
            DocumentChunk(
                id=str(row["id"]),
                document_id=str(row["document_id"]),
                chunk_index=row["chunk_index"],
                content=row["content"],
                metadata=row["metadata"],
            )
            for row in rows
        ]

    def delete_document(self, document_id: str) -> bool:
        with self.db.connection() as conn:
            result = conn.execute(
                "DELETE FROM documents WHERE id = %s",
                (document_id,),
            )

        return result.rowcount > 0