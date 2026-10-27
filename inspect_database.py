import json
import os

from dotenv import load_dotenv
from src.database.connection import Database

load_dotenv()
dsn = os.environ["DATABASE_URL"]

with Database(dsn) as db:
    with db.connection() as conn:

        # 1. Column type
        print("== metadata column definition ==")
        rows = conn.execute(
            """
            SELECT table_name, column_name, data_type
            FROM information_schema.columns
            WHERE column_name = 'metadata'
            ORDER BY table_name
            """
        ).fetchall()
        for table, col, dtype in rows:
            print(f"  {table}.{col}: {dtype}")

        # 2. Document-level metadata
        print("\n== documents.metadata ==")
        for filename, meta in conn.execute(
            "SELECT filename, metadata FROM documents"
        ).fetchall():
            print(f"\n[{filename}]")
            print(json.dumps(meta, indent=2, ensure_ascii=False))

        # 3. Chunk-level metadata (first 3 chunks)
        print("\n== document_chunks.metadata (first 3 chunks) ==")
        for idx, content, meta in conn.execute(
            """
            SELECT chunk_index, left(content, 80), metadata
            FROM document_chunks
            ORDER BY document_id, chunk_index
            LIMIT 3
            """
        ).fetchall():
            print(f"\nchunk {idx}: {content!r}...")
            print(json.dumps(meta, indent=2, ensure_ascii=False))

        # 4. Which keys exist, and what type each value is
        print("\n== keys inside chunk metadata ==")
        for key, jtype, n in conn.execute(
            """
            SELECT key, jsonb_typeof(value) AS value_type, count(*) AS n
            FROM document_chunks, jsonb_each(metadata)
            GROUP BY key, jsonb_typeof(value)
            ORDER BY key
            """
        ).fetchall():
            print(f"  {key:<15} {jtype:<8} in {n} chunks")