# Conference Sessions Triage Agent

An AI agent built with **Google ADK** that helps a clinical researcher triage hundreds of medical conference sessions and decide which ones are relevant for their work.

Inspired by the Day Nine medical conference use case (7,000 sessions, three days of manual keyword search in Excel) that the Connected Insight team has tackled.

## What this demonstrates

1. **Problem decomposition**: not every subproblem needs an LLM. Some tools are deterministic, some use embeddings, some use LLM reasoning. The agent picks the right tool per request.
2. **Hybrid retrieval**: BM25 keyword search + dense vector search + Reciprocal Rank Fusion + LLM reranking. This is what real production retrieval looks like, not just a single vector lookup.
3. **Google ADK end-to-end**: a `LlmAgent` with custom function tools, run programmatically and via the ADK Web UI.
4. **Stack consistency with Connected Insight**: Python, Google ADK, Gemini for LLM and embeddings. ChromaDB for vectors locally (with the abstraction in place to swap to Elasticsearch in production).

## Architecture

```
                    ┌────────────────────────┐
                    │    User question       │
                    └────────────┬───────────┘
                                 │
                    ┌────────────▼────────────┐
                    │   Root LlmAgent (ADK)   │
                    │   gemini-2.5-flash      │
                    └────┬───────┬───────┬────┘
                         │       │       │
            ┌────────────┘       │       └─────────────┐
            │                    │                     │
   ┌────────▼────────┐  ┌────────▼────────┐  ┌────────▼────────┐
   │  hybrid_search  │  │  filter_by_meta │  │ summarize_for_  │
   │                 │  │                 │  │  role           │
   │ BM25 + Vector   │  │  SQL filter     │  │  LLM only       │
   │ + RRF + Rerank  │  │  NO LLM         │  │                 │
   └─────────────────┘  └─────────────────┘  └─────────────────┘
            │                    │                     │
   ┌────────▼────────┐  ┌────────▼────────┐
   │ ChromaDB +      │  │  SQLite         │
   │ rank_bm25       │  │                 │
   └─────────────────┘  └─────────────────┘
```

**Three tools, three patterns:**

| Tool | Uses LLM? | Why |
|------|-----------|-----|
| `hybrid_search_sessions` | Embeddings + reranker | Semantic intent matters |
| `filter_sessions_by_metadata` | NO | Exact filters by track, date, type are deterministic |
| `summarize_for_role` | YES | Adapting tone and emphasis to a role is reasoning |

## Setup (one time)

### 1. Python environment

You need Python 3.10+. Recommended: 3.11.

```bash
cd conference_triage_agent
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. API key

Edit `conference_agent/.env` and put your Gemini API key:

```
GOOGLE_API_KEY=your_key_here
GOOGLE_GENAI_USE_VERTEXAI=FALSE
```

> Get a free key at https://aistudio.google.com/apikey

### 3. Build the dataset and the indexes

This generates 200 synthetic conference sessions, populates SQLite for filtering and ChromaDB for vector search, and computes BM25 vocabularies.

```bash
python build_dataset.py
python ingest.py
```

You should see:

```
Generated 200 sessions in data/sessions.db
Indexed 200 sessions in data/chroma_db
BM25 index ready
```

## Run the demo

### Option A: ADK Web UI (recommended for the live demo)

From the project root:

```bash
adk web
```

Open http://localhost:8000 in the browser. Select `conference_agent` in the dropdown, top-left.

### Option B: ADK CLI

```bash
adk run conference_agent
```

### Option C: programmatic Python script (good for showing the agent reasoning in the terminal)

```bash
python run_demo.py
```

This runs three pre-baked queries that hit the three tools.

## Demo queries that work well

1. **"I'm a clinical researcher in rare diseases focusing on complement-mediated nephropathies. Which sessions should I attend?"**
   → triggers `hybrid_search_sessions` (semantic search).

2. **"Show me all Phase 3 oncology sessions on day 2."**
   → triggers `filter_sessions_by_metadata` (deterministic SQL).

3. **"Summarize the top 3 sessions for a regulatory affairs lead."**
   → triggers `hybrid_search_sessions` then `summarize_for_role` (chain of tools).

## Project structure

```
conference_triage_agent/
├── README.md
├── DEMO_SCRIPT.md            # what to say on Monday, paragraph by paragraph
├── requirements.txt
├── build_dataset.py          # generates 200 synthetic sessions
├── ingest.py                 # populates SQLite + ChromaDB + BM25
├── run_demo.py               # standalone Python demo (no ADK Web)
├── retrieval/
│   ├── __init__.py
│   ├── embeddings.py         # Gemini text-embedding wrapper
│   ├── vector_store.py       # ChromaDB wrapper (swappable for Elasticsearch)
│   ├── bm25_index.py         # rank-bm25 wrapper
│   ├── hybrid.py             # RRF fusion + reranker
│   └── sql_filter.py         # SQLite metadata filter
├── conference_agent/         # ADK agent package (this name = agent name in ADK Web)
│   ├── __init__.py           # imports agent.py (required by ADK)
│   ├── agent.py              # root_agent definition + tools
│   └── .env                  # GOOGLE_API_KEY (gitignored)
└── data/
    ├── sessions.db           # SQLite with metadata
    └── chroma_db/            # vector store
```

## Production migration notes

Things this demo does locally that would change in production at Connected Insight:

| Component | This demo | Production |
|-----------|-----------|------------|
| Vector store | ChromaDB local | **Elasticsearch** with dense_vector + BM25 native (saves a layer) |
| BM25 | rank-bm25 in memory | Elasticsearch native |
| Reranker | Gemini Flash via prompt | Dedicated cross-encoder model on Vertex AI |
| Sessions data | sqlite3 | Postgres or BigQuery, ingested by data engineering team |
| Deployment | local | Vertex AI Agent Engine, same one ADK supports natively |
| Auth | API key in .env | Workload Identity / corporate OAuth |
| Observability | print statements | OpenTelemetry traces, ADK has built-in support |

## What I cannot demo here but would build next

- **Evaluation harness**: a labeled set of 50 queries with expected top-3 results, computing recall@k and MRR. ADK has `adk eval` built in for this.
- **Conversation memory**: switching from `InMemorySessionService` to `VertexAiSessionService` for persistence.
- **Multi-agent**: a sub-agent specialized for "build my schedule" that handles conflict resolution as a separate concern.
