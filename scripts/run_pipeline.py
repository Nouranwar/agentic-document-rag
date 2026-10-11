import sys
from pathlib import Path

from src.config import settings
from src.database.connection import Database
from src.exceptions import DuplicateDocumentError
from src.ingestion.chunker import FixedSizeChunker
from src.ingestion.pipeline import DocumentPipeline
from src.repositories.postgres import PostgresDocumentRepository

FILE_PATH = "data/raw/myfile.pdf"   # .pdf, .docx or .txt
SAVE_TO_DB = True                  # False = preview only, True = store in Postgres
CHUNK_SIZE = settings.chunk_size
CHUNK_OVERLAP = settings.chunk_overlap
SHOW_FULL_TEXT = False              # True = print whole chunks instead of 200 chars

def main() -> int:
    path = Path(FILE_PATH)
    if not path.is_file():
        print(f"ERROR: file not found: {path.resolve()}", file=sys.stderr)
        return 1

    pipeline = DocumentPipeline(chunker=FixedSizeChunker(CHUNK_SIZE, CHUNK_OVERLAP))

    try:
        result = pipeline.process(str(path))
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        return 1

    print(f"File:    {path.name}")
    print(f"Chunks:  {len(result.chunks)}")

    if not result.chunks:
        print("WARNING: no text extracted (scanned/image-only PDF or empty file?)")
        return 0

    if SAVE_TO_DB:
        try:
            with Database(settings.require_database_url()) as db:
                PostgresDocumentRepository(db).save(result)
            print(f"Saved to database (document id: {result.document.id})")
        except DuplicateDocumentError:
            print("Already in the database, nothing saved.")
        except Exception as e:
            print(f"ERROR saving: {type(e).__name__}: {e}", file=sys.stderr)
            return 1
    else:
        print("Preview only (SAVE_TO_DB = False), nothing stored.")

    for c in result.chunks:
        text = c.content if SHOW_FULL_TEXT else c.content[:200] + ("..." if len(c.content) > 200 else "")
        print(f"\n--- chunk {c.chunk_index} [chars {c.start_char}-{c.end_char}] ---\n{text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

