# agentic-document-rag

An agentic RAG chatbot over local documents: chunked with recursive character chunking,
embedded with a local Qwen embedding model (1024-dim), stored in **pgvector** (Postgres),
and answered by a Groq-hosted LLM with conversation-aware query rewriting.

---

## How to run

### Prerequisites

- Docker Desktop (with the pgvector container)
- Python 3.13 with the project venv (`rag-env/`)
- A `.env` file in the repo root:

```env
DATABASE_URL=postgresql://postgres:postgres@127.0.0.1:5434/rag_db
GROQ_API_KEY=gsk_...
GROQ_MODEL=qwen/qwen3.8-27b
QUERY_REWRITE=true
```

The agent workflow uses `qwen/qwen3-32b` for fast routing calls by default.
Override it with `AGENT_FAST_MODEL` if your Groq account uses a different
available model.

> The database is **port 5434** (not the default 5432), user/password `postgres`/`postgres`,
> database `rag_db`. pgAdmin must use the same values — port 5432 on this machine is a
> different, native PostgreSQL 18 instance. Keep Docker Desktop **unpaused** while using
> the app, or the port goes stale and connections fail.

### 1. Start the database

```powershell
docker compose up -d
```

### 2. Apply migrations

```powershell
.\rag-env\Scripts\python.exe scripts/init_db.py
```

Creates `documents`, `document_chunks`, `chat_sessions`, `chat_messages`, plus soft-delete /
audit history (`audit_log`, `active_chunks` view). Safe to re-run — already-applied
migrations are skipped via the `schema_migrations` table.

### 3. Chunk + embed + store the documents

Put files (`.pdf`, `.docx`, `.txt`, `.md`) in `docs/`, then:

```powershell
.\rag-env\Scripts\python.exe scripts/ingest_doc.py
```

What happens:

1. `docs/` files are loaded and cleaned, then chunked with **`RecursiveChunker(500, 50)`**
   — 500-char chunks with 50-char overlap, split on paragraphs → lines → sentences → words,
   so chunks respect natural document boundaries.
2. `documents` / `document_chunks` rows are saved (deduplicated by SHA-256 content hash —
   re-running never duplicates a document).
3. The vector collection `documents_collection` is **dropped and rebuilt**, and every chunk
   is embedded locally with `Qwen/Qwen3-Embedding-0.6B` (1024 dims, batched) and inserted
   as a pgvector `vector(1024)`.

> The embedding step runs on CPU and takes ~30–50 minutes for a 300-page PDF. Do not
> interrupt it — if you do, just re-run the script; it rebuilds from scratch.

### 4. Chat

```powershell
.\rag-env\Scripts\python.exe inference.py
```

| Command | Effect |
|---|---|
| *(type a question)* | RAG answer with retrieved chunks + scores |
| `/new` | Start a new session |
| `/history` | Show the stored transcript of the current session |
| `/rewrite on` / `/rewrite off` | Toggle query rewriting at runtime |
| `exit` | Quit |

Good test questions: `What is Agentic RAG?`, then a vague follow-up like
`How does it differ from normal RAG?` (exercises rewriting with history),
`What is the capital of France?` (should be refused — not in the corpus).

### Inspect the data in pgAdmin

```sql
SELECT count(*), vector_dims(vector) FROM documents_collection;   -- 340 rows, 1024 dims

SELECT v.id, c.chunk_index, d.filename, left(c.content, 70) AS preview
FROM documents_collection v
JOIN document_chunks c ON c.id = v.chunk_id
JOIN documents d       ON d.id = c.document_id
ORDER BY d.filename, c.chunk_index;
```

`active_chunks` is a convenience view (chunk text + `start_char`/`end_char` + source
filename) filtered to non-deleted documents.

---

## Query rewriting flow

Raw user questions are often bad search queries — pronouns and vague follow-ups
(*"and what should be done about them?"*) retrieve nothing useful on their own. The
rewriter turns each question into a **self-contained, keyword-rich search query** before
it hits the vector index — using the recent conversation as context.

### What happens on every turn

```
user: "How does it differ from normal RAG?"
        │
        ▼
┌─ 1. Load history ──────────────────────────────────────────────┐
│ ChatHistoryStore.get_recent_messages(session, limit=3)          │
│ → last 3 rows of chat_messages for this session                │
└──────────────┬─────────────────────────────────────────────────┘
               ▼
┌─ 2. Rewrite (QUERY_REWRITE=true) ──────────────────────────────┐
│ Prompt: "Recent conversation (use it only to understand the    │
│ latest question): ...  Latest question: How does it differ     │
│ from normal RAG?  Rewrite ONLY the latest question..."         │
│ LLM (temperature 0) → "How does Agentic RAG differ from        │
│ traditional RAG systems?"                                      │
│                                                                 │
│ Guards:                                                         │
│  • output too long / empty        → keep original question     │
│  • looks like an ANSWER not a     → keep original question     │
│    query (long prose, no "?")     (logged as rejected rewrite)  │
│  • cache on (history-hash|query)  → skip the LLM call          │
└──────────────┬─────────────────────────────────────────────────┘
               ▼
┌─ 3. Persist the user message ──────────────────────────────────┐
│ chat_messages: role='user', content=original question,         │
│ rewritten_query=rewritten (both stored, so you can compare)    │
└──────────────┬─────────────────────────────────────────────────┘
               ▼
┌─ 4. Retrieve + answer (RAGPipeline.ask) ───────────────────────┐
│ embed rewritten query → pgvector cosine search (k=3)           │
│ prompt = system prompt + retrieved chunks + recent conversation│
│          + question  → LLM answer                              │
└──────────────┬─────────────────────────────────────────────────┘
               ▼
┌─ 5. Persist the assistant message ─────────────────────────────┐
│ chat_messages: role='assistant', content=answer,               │
│ retrieved=[{text, score}...],                                  │
│ metadata={interaction_id, original_question, rewritten_query}  │
└────────────────────────────────────────────────────────────────┘
```

The same recent history is injected into the **answering** prompt too, so the LLM
understands follow-ups, not just the retriever.

### Where it's controlled

| Knob | Where | Effect |
|---|---|---|
| `QUERY_REWRITE=true/false` | `.env` (read once at startup) | Master switch |
| `/rewrite on\|off` | runtime, in the chatbot | Flip `rewriter.enabled` live |
| `context_messages=3` | `inference.py` → `QueryRewritingLLM(...)` | How many recent messages the rewriter sees |
| `cache_size=256` | `QueryRewritingLLM(...)` | In-memory cache keyed by history-hash + query |

With rewriting **off**, the raw question goes straight to retrieval (you can still see
this mode in evaluation runs: `Evaluator` records both `question` and `searched_query`).
