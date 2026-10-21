# Agentic RAG — Multi-Agent Architecture Plan

## Goal

Today the project has a **linear** RAG flow ([`RAGpipline.py`](src/RAG/RAGpipline.py)): embed → retrieve → (feedback re-rank) → generate. It can't tell whether the retrieved chunks are relevant, whether the answer is grounded, or whether the question needs another tool (like listing or comparing documents).

This plan adds an **agent layer** in `src/agents/` built on **LangGraph**:

1. **Supervisor agent**: understands the user's intent and sends work to specialist agents. It loops until the request is fully answered.
2. **Retrieval agent (Corrective + Self-RAG sub-graph)**: plans queries → hybrid retrieval + rerank → grades relevance → rewrites and retries if needed → generates a cited answer → checks its own answer for hallucinations and completeness.
3. **Document agent (ReAct + tools)**: list, summarise and compare documents using the existing [`PostgresDocumentRepository`](src/repositories/postgres.py).
4. **Extension slots** designed in from day one: conversation memory (checkpointer + `contextualize` node), FastAPI streaming, and an optional web-search agent (disabled).

The existing ingestion, vector DB, LLM provider and evaluation modules are **reused, not rewritten**. The agent layer only depends on them through thin service adapters.

---

## User Review Required

> [!IMPORTANT]
> **Scope of this implementation round (Phase 1):** agent core only, meaning state, services, tools, retrieval sub-graph, document agent, supervisor, in-memory conversation memory, CLI runner and unit tests. The Postgres checkpointer, FastAPI and evaluation integration are designed here but built in Phases 2–4 (see [Roadmap](#roadmap)).

> [!WARNING]
> **The agents won't run until these existing issues are fixed.** You said you'll handle fixes separately, so I won't touch them:
> - [`PGVectorProvider.py:43`](src/database/vectordb/providers/PGVectorProvider.py): `self.is_collectio  n_existed()` is a **SyntaxError**, so the module can't be imported.
> - [`Qwen.py:22`](src/llm/llmProvider/Qwen.py) and [`ingest_doc.py:35`](scripts/ingest_doc.py): a **hard-coded Groq API key**. It is committed to the repo and should be revoked. The `"gsk_…" or os.getenv(...)` pattern means `.env` is never read.
> - [`ingest_doc.py`](scripts/ingest_doc.py): `create_collection(COLLECTION_NAME, embedding_size=…)` and `insert_many(COLLECTION_NAME, texts, …)` pass arguments in the wrong positions compared with the provider's signatures.
> - `requirements.txt` is **UTF-16** encoded and is missing `psycopg`, `psycopg_pool`, `rank_bm25` and `nltk`.
>
> Unit tests in this plan use fakes, so they **will pass without these fixes**. Only the end-to-end CLI needs them.

> [!NOTE]
> **New dependencies (Phase 1):** `langgraph`, `langchain-core`, `langchain-groq`. Phase 2+ adds `langgraph-checkpoint-postgres`, `fastapi`, `uvicorn` and `sse-starlette`.

---

## Open Questions

> [!IMPORTANT]
> 1. **Model per role.** Routing, grading and self-checks are short, structured calls. I propose a **fast model** (e.g. `llama-3.1-8b-instant` on Groq) for those and keep your Qwen model for planning and generation. Both are configurable through env vars. Is that OK, or should every role use the Qwen model?
> 2. **Citation metadata.** [`RetrievedDocument`](src/models.py) only has `text` and `score`. For citations (`[1] The-History-of-AI.pdf, chunk 12`) and the document agent's `search_in_document(filename)` tool, I'd add **optional** fields (`chunk_id`, `document_id`, `filename`, `chunk_index`, all defaulting to `None`, so nothing breaks) and select them in the provider's SQL. Can I make this small additive change in Phase 1? If not, citations fall back to `[n]` indexes only.
> 3. **Out-of-scope questions** (e.g. "capital of France"). Should the supervisor **refuse politely** (current system-prompt behaviour) or **answer small talk / general questions directly** without retrieval?
> 4. **Loop budgets.** Proposed defaults: max **2** query rewrites, max **1** regeneration after a failed grounding check, max **4** supervisor hops. Are these OK?

---

## Architecture Overview

### Layers

```mermaid
flowchart TB
    subgraph Interface["Interface layer"]
        CLI["scripts/chat_agent.py (Phase 1)"]
        API["src/api FastAPI + SSE (Phase 3)"]
    end

    subgraph Agents["src/agents - LangGraph"]
        SUP["Supervisor graph"]
        RAG["Retrieval agent (CRAG / Self-RAG sub-graph)"]
        DOC["Document agent (ReAct + tools)"]
        WEB["Web agent (slot, disabled)"]
        MEM[("Checkpointer: MemorySaver -> PostgresSaver")]
    end

    subgraph Services["src/agents/services - adapters"]
        RS["RetrievalService"]
        DS["DocumentService"]
        LLMA["llm.py: chat model per role"]
    end

    subgraph Existing["Existing modules (reused)"]
        PGV["PGVectorProvider: vector / BM25 / hybrid RRF"]
        RR["ChunkReranker (bge-reranker)"]
        FB["FeedbackStore"]
        REPO["PostgresDocumentRepository"]
        QW["QwenProvider (embeddings + Groq)"]
    end

    CLI --> SUP
    API --> SUP
    SUP --> RAG
    SUP --> DOC
    SUP -.-> WEB
    SUP <--> MEM
    RAG --> RS
    DOC --> DS
    DOC --> RS
    RAG --> LLMA
    SUP --> LLMA
    RS --> PGV
    RS --> RR
    RS --> FB
    RS --> QW
    DS --> REPO
    LLMA --> QW
```

### Design principles

| Principle | How it shows up |
|---|---|
| **Dependency injection** | Graphs are built by `build_agent_system(...)`, which receives services and models. Tests inject fakes. |
| **Services, not providers, inside nodes** | Nodes never touch SQL or `PGVectorProvider` directly; they call `RetrievalService` / `DocumentService`. |
| **Structured outputs for every decision** | Routing, grading and reflection return Pydantic models (`with_structured_output`), so there's no fragile string parsing. |
| **Bounded loops** | Every cycle has a counter in state plus a LangGraph `recursion_limit` as a hard stop. |
| **Graceful degradation** | If a grader or checker fails, the node logs it and treats the result as "pass", so a broken checker never blocks an answer. |
| **Cheap before expensive** | Reranker scores sort chunks first, so the LLM grader only judges borderline chunks. |

---

## Agent Designs

### Complete LangGraph Agents Graph (End-to-End View)

This diagram shows how the **Supervisor StateGraph**, the **Retrieval Sub-Graph (CRAG + Self-RAG)**, and the **Document ReAct Sub-Graph** connect together inside LangGraph, along with state persistence (`Checkpointer`) and the underlying services:

```mermaid
flowchart TB
    START(["__start__ (User Question + thread_id)"])
    END_NODE(["__end__ (Final Answer + Citations)"])
    CKPT[("LangGraph Checkpointer\nMemorySaver / PostgresSaver")]

    subgraph SUP_GRAPH["Supervisor StateGraph (SupervisorState)"]
        CTX["contextualize\n(History + Follow-up -> Standalone Question)"]
        SUP{"supervisor\n(RouteDecision: next, task)"}
        DIR["direct_answer\n(Greeting / Polite Refusal)"]
        SYN["synthesize\n(Merge agent_results + Citations)"]
    end

    subgraph RET_GRAPH["retrieval_agent Sub-Graph (RetrievalState: CRAG + Self-RAG)"]
        PLAN["plan_queries\n(Decompose & Fix Typos -> 1..3 Sub-Queries)"]
        RET["retrieve\n(Hybrid Search: Vector + BM25 -> RRF -> Rerank -> Feedback)"]
        GRADE["grade_documents\n(Score Thresholds + Batch LLM Grader)"]
        DEC_GRADE{"Enough Relevant\nChunks?"}
        TQ["transform_query\n(Rewrite Query Based on Missing Info)"]
        GEN["generate\n(Write Answer with Inline [n] Citations)"]
        REF{"reflect\n(Grounded? Answers Task?)"}
        NA["no_answer\n('Not found in documents')"]
        RET_OUT(["Return AgentResult to Supervisor"])
    end

    subgraph DOC_GRAPH["document_agent Sub-Graph (ReAct Agent)"]
        REACT{"agent (LLM)\nReason & Pick Tool"}
        TOOLS["ToolNode\n- list_documents\n- get_document_info\n- summarize_document\n- compare_documents\n- search_in_document"]
        DOC_OUT(["Return AgentResult to Supervisor"])
    end

    %% Main Supervisor Flows
    START --> CTX
    CKPT <-->|"load / save messages"| SUP_GRAPH
    CTX --> SUP

    SUP -->|"next = 'retrieval'"| PLAN
    SUP -->|"next = 'documents'"| REACT
    SUP -->|"next = 'direct'"| DIR
    SUP -->|"next = 'finish'\n(or hops >= MAX_HOPS)"| SYN

    %% Retrieval Sub-Graph Internal Flows
    PLAN --> RET
    RET --> GRADE
    GRADE --> DEC_GRADE
    DEC_GRADE -->|"Yes"| GEN
    DEC_GRADE -->|"No & rewrites < MAX"| TQ
    DEC_GRADE -->|"No & budget spent"| NA
    TQ -->|"rewrites += 1"| RET

    GEN --> REF
    REF -->|"Grounded & Complete"| RET_OUT
    REF -->|"Hallucinated & regen < MAX"| GEN
    REF -->|"Incomplete & rewrites < MAX"| TQ
    REF -->|"Budget spent"| RET_OUT
    NA --> RET_OUT

    %% Document Sub-Graph Internal Flows
    REACT -->|"tool_calls"| TOOLS
    TOOLS -->|"ToolMessage"| REACT
    REACT -->|"Final response"| DOC_OUT

    %% Return to Supervisor Loop
    RET_OUT -->|"append agent_results\nhops += 1"| SUP
    DOC_OUT -->|"append agent_results\nhops += 1"| SUP
    DIR --> SYN
    SYN --> END_NODE
```

---

### 1. Supervisor graph (top level)

```mermaid
flowchart TD
    START([START]) --> CTX["contextualize: follow-up -> standalone question"]
    CTX --> SUP{"supervisor: RouteDecision"}
    SUP -- "retrieval" --> RAG["retrieval_agent (sub-graph)"]
    SUP -- "documents" --> DOC["document_agent (ReAct)"]
    SUP -- "direct" --> DIR["direct_answer: small talk / refusal"]
    SUP -- "finish" --> SYN["synthesize: merge agent results + citations"]
    RAG --> SUP
    DOC --> SUP
    DIR --> SYN
    SYN --> END([END])
```

- **`contextualize`** uses `messages` history to rewrite a follow-up ("what about his later work?") into a standalone question. If there's no history, it passes the question through unchanged and makes no LLM call.
- **`supervisor`** returns `RouteDecision{next, task, reasoning}`. It can call several agents in turn, e.g. *"Compare what the PDF says about the AI winter with the summary of the other doc"* → `documents` → `retrieval` → `finish`. Each agent's output is appended to `agent_results`. The supervisor is forced to `finish` once `hops >= MAX_HOPS`.
- **`synthesize`**: if there's only one agent result, return it as-is (no LLM call). If there are several, an LLM call merges them and keeps their citations.

### 2. Retrieval agent: Corrective + Self-RAG sub-graph

```mermaid
flowchart TD
    S([task in]) --> PLAN["plan_queries: decompose + rewrite -> 1..3 sub-queries"]
    PLAN --> RET["retrieve: hybrid RRF + rerank per sub-query, dedupe"]
    RET --> GRADE["grade_documents: score threshold + LLM for borderline"]
    GRADE --> D1{"enough relevant chunks?"}
    D1 -- "yes" --> GEN["generate: cited answer from relevant chunks"]
    D1 -- "no and rewrites < MAX" --> TQ["transform_query: rewrite using what was missing"]
    D1 -- "no and budget spent" --> NA["no_answer: honest 'not in the documents'"]
    TQ --> RET
    GEN --> REF{"reflect: grounded? answers question?"}
    REF -- "ok" --> OUT([result out])
    REF -- "not grounded and regen < MAX" --> GEN
    REF -- "doesn't answer and rewrites < MAX" --> TQ
    REF -- "budget spent" --> OUT
    NA --> OUT
```

| Node | Uses | LLM calls |
|---|---|---|
| `plan_queries` | `QueryPlan{sub_queries: list[str]}`. Reuses the rules from [`query_rewriter.py`](src/RAG/query_rewriter.py) | 1 |
| `retrieve` | `RetrievalService.search(q, k)` → hybrid + cached reranker + feedback boost | 0 |
| `grade_documents` | score ≥ `HIGH` → keep; score < `LOW` → drop; anything in between is graded in **one batched** call → `DocGrades{relevant_ids}` | 0–1 |
| `transform_query` | rewrites using the original question + the gaps found | 1 |
| `generate` | `[n] (filename)` labelled context → answer with inline `[n]` citations | 1 |
| `reflect` | **single** call → `Reflection{grounded: bool, answers_question: bool, missing: str}` | 1 |

**Happy path: 4 LLM calls** (plan, maybe grade, generate, reflect), plus the supervisor's 1. Worst case is bounded by the loop budgets (about 10).

### 3. Document agent: ReAct with tools

Built with `langgraph.prebuilt.create_react_agent(model, tools, prompt)`:

| Tool | Backed by | Purpose |
|---|---|---|
| `list_documents()` | `DocumentService.list()` → `repo.list_documents()` | "What documents do you have?" |
| `get_document_info(name_or_id)` | `repo.get_document` + chunk count | metadata, upload date |
| `summarize_document(name_or_id, focus?)` | map-reduce over `repo.get_chunks()` (batched and capped) | "Summarise the AI history PDF" |
| `compare_documents(a, b, aspect)` | two focused summaries → comparison | "How do doc A and B differ on X?" |
| `search_in_document(name, query)` | `RetrievalService.search(..., filename=name)` | targeted lookup *(needs Open Question 2)* |

All tools are **read-only**. Mutating tools (delete/restore) are deliberately left out of the agent.

### 4. Web agent (slot only)

The router enum includes a `web` value behind `AGENT_ENABLE_WEB=false`. When it's disabled, the supervisor prompt doesn't offer it and the edge isn't added. Nothing is implemented in Phase 1.

---

## State Model

```python
# src/agents/state.py
from typing import Annotated, Literal, TypedDict
from operator import add
from langgraph.graph.message import add_messages
from langchain_core.messages import AnyMessage

class Citation(TypedDict):
    index: int
    text: str
    score: float
    filename: str | None
    chunk_id: str | None

class AgentResult(TypedDict):
    agent: Literal["retrieval", "documents", "direct", "web"]
    task: str
    answer: str
    citations: list[Citation]
    status: Literal["ok", "no_answer", "error"]

class SupervisorState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]   # chat history (memory)
    question: str                                         # standalone question
    next: str
    task: str                                             # instruction for the next agent
    agent_results: Annotated[list[AgentResult], add]
    hops: int
    final_answer: str
    citations: list[Citation]

class RetrievalState(TypedDict):
    task: str
    sub_queries: list[str]
    candidates: list[Citation]
    relevant: list[Citation]
    answer: str
    reflection: dict
    rewrites: int
    regenerations: int
    status: Literal["ok", "no_answer", "error"]
```

Structured decision schemas (`src/agents/schemas.py`):

```python
class RouteDecision(BaseModel):
    next: Literal["retrieval", "documents", "direct", "finish"]
    task: str = Field(description="Self-contained instruction for the chosen agent")
    reasoning: str

class QueryPlan(BaseModel):
    sub_queries: list[str] = Field(min_length=1, max_length=3)

class DocGrades(BaseModel):
    relevant_ids: list[int]

class Reflection(BaseModel):
    grounded: bool
    answers_question: bool
    missing: str = ""
```

---

## Proposed Changes

### Dependencies

#### [MODIFY] requirements.txt
Add `langgraph`, `langchain-core` and `langchain-groq`, keeping the file's existing UTF-16 encoding. Nothing else in the file is changed.

---

### Agent configuration and LLM adapter

#### [NEW] src/agents/config.py
A frozen `AgentSettings` dataclass loaded from env vars:
`AGENT_GENERATOR_MODEL`, `AGENT_FAST_MODEL`, `AGENT_MAX_REWRITES=2`, `AGENT_MAX_REGENERATIONS=1`, `AGENT_MAX_HOPS=4`, `AGENT_RETRIEVAL_K=5`, `AGENT_RERANK_CANDIDATES=15`, `AGENT_GRADE_HIGH`, `AGENT_GRADE_LOW`, `AGENT_ENABLE_WEB=false`, `AGENT_RECURSION_LIMIT=25`.

#### [NEW] src/agents/llm.py
```python
def get_chat_model(role: Literal["generator", "fast"], settings: AgentSettings,
                   api_key: str | None = None) -> BaseChatModel:
    model = settings.generator_model if role == "generator" else settings.fast_model
    return ChatGroq(model=model, api_key=api_key or os.getenv("GROQ_API_KEY"),
                    temperature=0.0 if role == "fast" else 0.2)
```
A helper strips Qwen's `<think>…</think>` blocks, matching [`Qwen.py:84`](src/llm/llmProvider/Qwen.py). The existing `BaseLLMProvider` is still used for **embeddings** so query vectors match the stored ones.

#### [NEW] src/agents/prompts.py
All prompts in one place: supervisor, contextualize, query planner, grader, transform, generator (domain prompt taken from [`RAGpipline.py:9`](src/RAG/RAGpipline.py) plus citation rules), reflection, synthesizer, document-agent system prompt.

#### [NEW] src/agents/schemas.py, src/agents/state.py
As shown above.

---

### Services (adapters over existing code)

#### [NEW] src/agents/services/retrieval_service.py
```python
class RetrievalService:
    """Single entry point for agent retrieval. Caches heavy models once per process."""
    def __init__(self, vector_db: VectorDBInterface, embedder: BaseLLMProvider,
                 reranker: ChunkReranker | None = None,
                 feedback: FeedbackStore | None = None,
                 feedback_weight: float = 0.05): ...

    def search(self, query: str, k: int = 5, candidates: int = 15,
               filename: str | None = None) -> list[Citation]:
        vec = self._embed(query)                       # is_query=True
        hits = self.vector_db.hybrid_search(query, vec, limit=candidates)
        hits = self.reranker.rerank(query, hits, top_k=k)   # reranker loaded once
        return self._apply_feedback(vec, hits)          # same math as RAGPipeline._rank
```
It goes around `PGVectorProvider.search_with_rerank` on purpose, because that method builds a new `CrossEncoder` on every call. The provider itself isn't modified.

#### [NEW] src/agents/services/document_service.py
Thin read-only wrapper over `PostgresDocumentRepository`. It resolves a document by **id or (fuzzy) filename** and caps how much chunk text is returned for summaries.

---

### Tools

#### [NEW] src/agents/tools/retrieval_tools.py
`make_retrieval_tools(service)` → `search_documents`, `search_in_document` (`@tool` with typed args).

#### [NEW] src/agents/tools/document_tools.py
`make_document_tools(doc_service, llm)` → `list_documents`, `get_document_info`, `summarize_document`, `compare_documents`.

Tools are created by factories (closures over services), so they're easy to fake in tests.

---

### Nodes and graphs

#### [NEW] src/agents/nodes/contextualize.py
#### [NEW] src/agents/nodes/supervisor.py
`supervisor_node`, `direct_answer_node`, `synthesize_node`, and the routing function `route_from_supervisor(state)`.

#### [NEW] src/agents/nodes/retrieval_nodes.py
`plan_queries`, `retrieve`, `grade_documents`, `transform_query`, `generate`, `reflect`, `no_answer`, plus the edge functions `decide_after_grade` and `decide_after_reflect`.

#### [NEW] src/agents/graphs/retrieval_graph.py
```python
def build_retrieval_graph(service, fast_llm, gen_llm, settings) -> CompiledGraph:
    g = StateGraph(RetrievalState)
    g.add_node("plan_queries", partial(plan_queries, llm=gen_llm))
    g.add_node("retrieve", partial(retrieve, service=service, settings=settings))
    g.add_node("grade_documents", partial(grade_documents, llm=fast_llm, settings=settings))
    g.add_node("transform_query", partial(transform_query, llm=gen_llm))
    g.add_node("generate", partial(generate, llm=gen_llm))
    g.add_node("reflect", partial(reflect, llm=fast_llm))
    g.add_node("no_answer", no_answer)
    g.add_edge(START, "plan_queries")
    g.add_edge("plan_queries", "retrieve")
    g.add_edge("retrieve", "grade_documents")
    g.add_conditional_edges("grade_documents", partial(decide_after_grade, settings=settings),
                            ["generate", "transform_query", "no_answer"])
    g.add_edge("transform_query", "retrieve")
    g.add_edge("generate", "reflect")
    g.add_conditional_edges("reflect", partial(decide_after_reflect, settings=settings),
                            {"end": END, "generate": "generate", "transform_query": "transform_query"})
    g.add_edge("no_answer", END)
    return g.compile()
```

#### [NEW] src/agents/graphs/document_graph.py
`build_document_agent(gen_llm, tools)` → `create_react_agent(...)`.

#### [NEW] src/agents/graphs/supervisor_graph.py
It wraps each sub-graph in an adapter node that maps `SupervisorState.task` to the sub-graph input and maps the sub-graph output back to an `AgentResult` appended to `agent_results`, with `hops += 1`. It compiles with `checkpointer=MemorySaver()` by default (any `BaseCheckpointSaver` can be injected).

#### [NEW] src/agents/system.py
The public entry point:
```python
class AgentSystem:
    def __init__(self, graph, settings): ...
    def ask(self, question: str, thread_id: str = "default") -> dict:
        """returns {answer, citations, trace: [agent, status], thread_id}"""
    def stream(self, question: str, thread_id: str = "default"):
        """yields node-level events (used later by the FastAPI SSE endpoint)"""

def build_agent_system(db: Database, llm_provider: BaseLLMProvider,
                       settings: AgentSettings | None = None,
                       checkpointer=None) -> AgentSystem: ...
```
`ask()` returns the same keys as `RAGPipeline.ask` (`answer`, `retrieved`), so the existing [`evaluator.py`](src/evaluation/evaluator.py) can run it unchanged in Phase 4.

#### [NEW] src/agents/__init__.py
Exports `build_agent_system`, `AgentSystem`, `AgentSettings`.

---

### Runner

#### [NEW] scripts/chat_agent.py
An interactive multi-turn CLI (same `thread_id` across turns, so memory works). It prints the answer, citations and an agent trace (e.g. `supervisor → retrieval[rewrite×1] → finish`). `/new` starts a new thread.

---

### Tests

#### [NEW] tests/agents/conftest.py
Fakes: `FakeRetrievalService` (canned `Citation` lists keyed by query), `FakeDocumentService`, and a scripted fake chat model that returns queued Pydantic objects / messages for `with_structured_output` and `bind_tools`.

#### [NEW] tests/agents/test_retrieval_graph.py
- Relevant chunks lead to `generate → reflect → end`, status `ok`, and the answer includes citations.
- Irrelevant chunks trigger `transform_query`, and the loop stops at `MAX_REWRITES` with `no_answer`.
- A failed grounding check regenerates once, then ends.
- A grader that raises an exception degrades gracefully (all borderline chunks are kept).

#### [NEW] tests/agents/test_supervisor_graph.py
- Routing to `retrieval`, `documents` and `direct`.
- A multi-hop request merges two agent results.
- The `MAX_HOPS` cap forces `finish`.
- Memory: the second turn on the same `thread_id` sees the first turn's messages, and `contextualize` rewrites the follow-up.

#### [NEW] tests/agents/test_tools.py
Document-tool name resolution and output caps.

---

## Roadmap

```mermaid
flowchart LR
    P0["Phase 0 (you): fix blockers + revoke key"] --> P1
    P1["Phase 1 (this plan): agent core + MemorySaver + CLI + tests"] --> P2
    P2["Phase 2: PostgresSaver memory, message trimming, citation metadata if deferred"] --> P3
    P3["Phase 3: FastAPI /chat SSE, /threads, /feedback"] --> P4
    P4["Phase 4: evaluation - agent vs baseline RAGPipeline, LangSmith tracing"]
```

| Phase | Deliverable |
|---|---|
| 2 | `langgraph-checkpoint-postgres` on the existing pgvector DB, a `trim_messages` window, thread listing |
| 3 | `POST /chat` (SSE via `AgentSystem.stream`), `GET /threads/{id}`, `POST /feedback` → `FeedbackStore` |
| 4 | `Evaluator(rag_pipeline=agent_system)` side-by-side with the baseline; extra metrics such as faithfulness and loop count |

---

## Verification Plan

### Automated tests
```powershell
pip install langgraph langchain-core langchain-groq pytest
pytest tests/agents -v
ruff check src/agents tests/agents
bandit -r src/agents
```
These run entirely on fakes, with no DB, Groq or models needed, so they work in CI.

### Manual verification (after the Phase 0 fixes)
```powershell
docker compose up -d
python scripts/ingest_doc.py
python scripts/chat_agent.py
```
Questions to try (based on [`ai_llm_rag_qa.json`](docs/ai_llm_rag_qa.json) / the AI-history PDF):
1. *"Who coined the term artificial intelligence and when?"* → `retrieval`, cited answer.
2. Follow-up *"What happened at that event?"* → `contextualize` resolves "that event".
3. *"Wht wsa the AI wnter?"* (typos) → planner rewrite, cited answer.
4. *"What documents do you have, and summarise the PDF"* → `documents` agent tools.
5. *"What is the capital of France?"* → `direct` refusal (or answer, depending on Open Question 3) with no retrieval.
6. A question that isn't in the docs → rewrite loop, then an honest "not found" within the budget.

