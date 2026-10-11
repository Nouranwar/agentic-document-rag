# Document Ingestion & Database Layer

Turns raw documents (PDF, DOCX, TXT) into clean chunks and stores them in PostgreSQL, ready for the vector search and chatbot components.

## How it works

```
file -> LoaderFactory -> Loader -> TextCleaner -> FixedSizeChunker -> ProcessedDocument
                                                                            |
                                                  PostgresDocumentRepository.save()
                                                                            |
                                                      documents + document_chunks (Postgres)
```

| Layer | Folder | Responsibility |
|---|---|---|
| Data shapes | `src/models.py`, `src/exceptions.py`, `src/config.py` | Shared dataclasses, custom errors, settings |
| Ingestion | `src/ingestion/` | Load, clean and chunk a file |
| Database | `src/database/` | Connection pool, migration runner, SQL schema |
| Repositories | `src/repositories/` | Abstract storage contract + Postgres implementation |
| Scripts | `scripts/` | Entry points: create schema, run the pipeline |

## Project structure

```
src/
├── config.py                  settings (chunk size, overlap, DATABASE_URL)
├── models.py                  Document, DocumentChunk, ProcessedDocument, AuditEntry
├── ingestion/
│   ├── loaders/
│   │   ├── base.py            BaseLoader (abstract)
│   │   ├── pdf_loader.py
│   │   ├── docx_loader.py
│   │   ├── text_loader.py
│   │   └── factory.py         LoaderFactory (picks loader by extension)
│   ├── cleaner.py             BaseCleaner + TextCleaner
│   ├── chunker.py             BaseChunker + FixedSizeChunker
│   └── pipeline.py            DocumentPipeline (load -> clean -> chunk)
├── database/
│   ├── connection.py          Database (connection pool)
│   ├── migrate.py             apply_migrations()
│   └── migrations/
│       ├── 01_init.sql
│       └── 02_tables_improvements.sql
└── repositories/
    ├── base.py                BaseDocumentRepository (abstract)
    └── postgres.py            PostgresDocumentRepository
scripts/
├── init_db.py                 create / update the database schema
└── run_pipeline.py            ingest a file (settings at the top of the file)
data/
├── samples/                   small test files
└── raw/                       real documents (git-ignored)
```

## Database design (ERD)

```mermaid
erDiagram
  DOCUMENTS ||--o{ DOCUMENT_CHUNKS : "has (FK, cascade)"
  DOCUMENTS ||--o{ AUDIT_LOG : "logged by trigger"
  DOCUMENT_CHUNKS ||--o| CHUNK_EMBEDDINGS : "embedded as (vector DB)"
  DOCUMENTS {
    uuid id PK
    text filename
    text file_type
    text source_path
    text content_hash "unique among active"
    text text
    jsonb metadata
    timestamptz uploaded_at
    timestamptz updated_at "auto trigger"
    timestamptz deleted_at "NULL = active"
  }
  DOCUMENT_CHUNKS {
    uuid id PK
    uuid document_id FK
    int chunk_index "unique per document"
    text content
    int start_char
    int end_char
    jsonb metadata
    timestamptz created_at
  }
  AUDIT_LOG {
    bigint id PK
    text entity_type
    uuid entity_id "no FK, survives purge"
    text action
    jsonb old_data
    jsonb new_data
    timestamptz changed_at
  }
  CHUNK_EMBEDDINGS {
    uuid chunk_id PK, FK
    text model
    vector embedding "pgvector"
    timestamptz created_at
  }
```

`CHUNK_EMBEDDINGS` is owned by the vector DB component and is not created by these migrations.

### Key rules

- **Soft delete:** deleting a document sets `deleted_at`; the row stays in the database but is hidden from normal reads. It can be restored. `hard_delete_document` removes it permanently (chunks cascade).
- **Duplicates:** `content_hash` (SHA-256 of the file) is unique only among non-deleted documents, so a deleted file can be uploaded again.
- **Timestamps:** `uploaded_at` is set on insert; `updated_at` is maintained automatically by a trigger.
- **History:** a trigger writes every create / update / soft_delete / restore / hard_delete of a document to `audit_log` (old and new row as JSON). It has no foreign key so history survives a purge.
- **Reading chunks for search:** always use the `active_chunks` view. It excludes chunks of deleted documents and exposes `filename` and `file_type`.

## Installation

### 1. Prerequisites

- Python 3.10 or newer
- PostgreSQL 14 or newer (tested with 17), including `psql` and pgAdmin 4
- Git

### 2. Clone and create the virtual environment

```bat
git clone <repo-url>
cd <repo-folder>
python -m venv rag-env
rag-env\Scripts\activate
```

### 3. Install Python dependencies

```bat
pip install -r requirements.txt
```

### 4. Install PostgreSQL (Windows)

1. Download the installer from https://www.postgresql.org/download/windows/
2. Keep PostgreSQL Server, pgAdmin 4 and Command Line Tools selected.
3. Set a password for the `postgres` superuser and keep port `5432`.
4. Leave "Upgrade Mode" unchecked. pgAgent is optional and not used by this project.
5. Verify in a new terminal: `psql --version`. If not found, add `C:\Program Files\PostgreSQL\17\bin` to PATH.

### 5. Create the database

In pgAdmin: right-click Databases, Create, Database, name it `rag_db`. Or with SQL:

```sql
CREATE DATABASE rag_db;
```

### 6. Configure the connection

Copy `.env.example` to `.env` and set:

```
DATABASE_URL=postgresql://postgres:YOUR_PASSWORD@localhost:5432/rag_db
```

### 7. Create the tables

From the project root:

```bat
python -m scripts.init_db
```

Expected output: `Applied migrations: 01_init, 02_tables_improvements` (or `none (already up to date)` on later runs). In pgAdmin, refresh `rag_db` and check Schemas, public, Tables.

## Usage

1. Put the document in `data/raw/` (supported: `.pdf`, `.docx`, `.txt`).
2. Open `scripts/run_pipeline.py` and edit the settings at the top:

```python
FILE_PATH = "data/raw/myfile.pdf"
SAVE_TO_DB = False      # False = preview only, True = store in Postgres
```

3. Run from the project root:

```bat
python -m scripts.run_pipeline
```

Run once with `SAVE_TO_DB = False` to check the chunks, then set it to `True` and run again. Re-running on the same file is safe (it reports "Already in the database").

### Verify the data

```sql
SELECT d.filename, d.uploaded_at, count(c.id) AS chunks
FROM documents d
LEFT JOIN document_chunks c ON c.document_id = d.id
WHERE d.deleted_at IS NULL
GROUP BY d.id
ORDER BY d.uploaded_at DESC;
```

### Repository API (for other components)

```python
from src.config import settings
from src.database.connection import Database
from src.repositories.postgres import PostgresDocumentRepository

with Database(settings.require_database_url()) as db:
    repo = PostgresDocumentRepository(db)
    repo.list_documents()                       # active documents (text not loaded)
    repo.get_document(doc_id)                   # full document with text
    repo.get_chunks(doc_id)
    repo.update_document(doc_id, filename="new.pdf", metadata={"tag": "x"})
    repo.soft_delete_document(doc_id)
    repo.restore_document(doc_id)
    repo.get_history(doc_id)
```

## Rules

- Never edit an applied migration. Add a new numbered file (`03_...sql`).
- Search chunks only through the `active_chunks` view.
- New file formats: add a `BaseLoader` subclass with `extensions` and register it in `LoaderFactory`.
- New chunking strategy: subclass `BaseChunker` and pass it to `DocumentPipeline`.

## Troubleshooting

| Error | Cause / fix |
|---|---|
| `No module named 'src'` | Run from the project root using `python -m scripts.run_pipeline` |
| `DATABASE_URL is not set` | Create `.env` in the project root with the connection string |
| `password authentication failed` | Wrong password or user in `DATABASE_URL` |
| `relation "documents" does not exist` | Run `python -m scripts.init_db` |
| `psql` not recognized | Add the PostgreSQL `bin` folder to PATH and reopen the terminal |
| `Already in the database` | The same file content is already stored (expected) |
| No text extracted | Likely a scanned or image-only PDF (OCR not supported yet) |

## Known limitations

- Chunking is character-based and can cut mid-sentence (a recursive chunker is planned).
- PDF page numbers are not tracked; DOCX tables are ignored.
- Scanned PDFs need OCR.
- `source_path` stores a local path; use shared storage once uploads go through an API.