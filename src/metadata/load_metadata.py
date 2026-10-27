# src/metadata/load_to_postgres.py
import hashlib
import json
import uuid
from pathlib import Path
import os 
from psycopg.types.json import Jsonb
from dotenv import load_dotenv
from src.database.connection import Database
from src.database.migrate import apply_migrations  # adjust to your runner's location

BASE_DIR = Path(__file__).resolve().parent            # src/metadata
PROJECT_ROOT = BASE_DIR.parents[1]                    # two levels up
DOCS_DIR = PROJECT_ROOT / "docs"
METADATA_DIR = DOCS_DIR / "metadata"   

CONTENT_KEYS = ("content", "text", "embed_text")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def normalize_record(rec: dict) -> tuple[str, dict]:
    content = next((rec[k] for k in CONTENT_KEYS if rec.get(k)), "")
    if isinstance(rec.get("metadata"), dict):
        metadata = dict(rec["metadata"])
    else:
        metadata = {k: v for k, v in rec.items() if k not in CONTENT_KEYS}
    if rec.get("embed_text") and rec["embed_text"] != content:
        metadata["embed_text"] = rec["embed_text"]
    return content, metadata

def already_loaded(conn, content_hash: str, filename: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM documents WHERE content_hash = %s OR filename = %s LIMIT 1",
        (content_hash, filename),
    ).fetchone()
    return row is not None


def load_one(conn, json_path: Path) -> str:
    """Returns 'loaded' or 'skipped'."""
    content_hash = file_sha256(json_path)

    if already_loaded(conn, content_hash, json_path.name):
        return "skipped"

    data = json.loads(json_path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        doc_meta = dict(data.get("document", {}))
        raw_chunks = data.get("chunks", [])
    else:
        doc_meta, raw_chunks = {}, data

    chunks = [normalize_record(r) for r in raw_chunks]
    doc_meta.update(num_chunks=len(chunks))

    doc_id = uuid.uuid4()
    conn.execute(
        """
        INSERT INTO documents (id, filename, file_type, source_path,
                               content_hash, text, metadata)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        """,
        (
            doc_id,
            json_path.name,                 # e.g. The-History-of-Artificial-Intelligence.json
            "json",
            str(json_path),
            content_hash,
            "\n\n".join(c for c, _ in chunks),
            Jsonb(doc_meta),
        ),
    )
    with conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO document_chunks (id, document_id, chunk_index, content, metadata)
            VALUES (%s, %s, %s, %s, %s)
            """,
            [(uuid.uuid4(), doc_id, i, c, Jsonb(m)) for i, (c, m) in enumerate(chunks)],
        )
    return "loaded"


def load_all(db: Database, metadata_dir: Path = METADATA_DIR) -> dict[str, list[str]]:
    result = {"loaded": [], "skipped": [], "failed": []}
    for json_path in sorted(metadata_dir.glob("*.json")):
        try:
            # one connection block per file: a bad file rolls back only itself
            with db.connection() as conn:
                status = load_one(conn, json_path)
            result[status].append(json_path.name)
            print(f"[{status}] {json_path.name}")
        except Exception as e:
            result["failed"].append(json_path.name)
            print(f"[failed] {json_path.name}: {e}")
    return result

if __name__ == "__main__":
    load_dotenv()
    dsn = os.getenv(
        "database_url",
        # "postgresql://postgres:YOUR_PASSWORD@localhost:5434/rag_db",
    )

    with Database(dsn) as db:  # opens the pool, closes it at the end
        apply_migrations(db)
        summary = load_all(db)

    print(
        f"\nDone: {len(summary['loaded'])} loaded, "
        f"{len(summary['skipped'])} skipped, {len(summary['failed'])} failed"
    )