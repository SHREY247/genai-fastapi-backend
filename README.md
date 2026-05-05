# GenAI FastAPI Backend — Applied GenAI Engineering

A **minimal, modular** FastAPI backend for the **Applied Generative AI Engineering** course.

---

## System Framing — Read This First

This is **not** an LLM application with some retrieval bolted on.

This is a **retrieval system** with an LLM at the end.

The LLM is the last 5% of the pipeline. The other 95% — ingestion, chunking, embedding, indexing, retrieval — determines whether the LLM produces a useful answer or a hallucinated one.

**Core principle**: The quality of your retrieval defines the ceiling of your generation. A perfect LLM cannot fix bad retrieval. A mediocre LLM with excellent retrieval will outperform a frontier model with poor retrieval.

This session teaches you to build and reason about that retrieval system.

---

## Branch Overview

| Branch | Session | What It Covers |
|--------|---------|----------------|
| `feature/session-4-llm-gateway` | Session 4 | Provider-agnostic LLM gateway (Groq, OpenAI, Anthropic) |
| `feature/session-7-rag-foundations` | Session 7 | RAG foundations — embeddings, FAISS, grounded answers |
| `session-8-interview-rag-ingestion` | Session 8 | Multi-source RAG — markdown + PDF ingestion, source-aware answers |
| `session-9-advanced-rag-frameworks` | Session 9 | Framework-based RAG — LlamaIndex, LangChain, BM25, query rewriting |
| `session10_retrieval_optimization` | Session 10 | Retrieval Optimization — BM25, Hybrid Search, Query Rewriting, multi-strategy comparison |
| `session11_rag_evaluation`        | Session 11 | Retrieval Evaluation & Observability — RAGAS, Custom Metrics, side-by-side comparison |
| `session13-agentic-foundations`   | Session 13 | Agentic Foundations — hand-rolled ReAct loop, tool calling, policy assistant demo |
| `session14-agent-reliability`     | Session 14 | Agent Reliability — structured JSON outputs, validation, retry/fallback, observability |
| `session15-multi-agent-systems`   | Session 15 | Multi-Agent Systems — Planner, Executor, Validator, Orchestrator with typed contracts |
| `session-16`                      | Session 16 | Control Layer Part 1 — Trace Layer (step-level visibility) + Evaluation Layer (deterministic scoring) |
| `session-17-adaptive-systems`     | Session 17 | Control Layer Part 2 — Execution Memory + Deterministic Control Policy (adaptive retries, skips, stops) |
| `session22_graph_runtime`         | Session 22 | Graph Runtime Engineering — LangGraph StateGraph, conditional routing, checkpointing, interrupt/resume |
| `session23_multi_agent_orchestration` | Session 23 | Controlled Multi-Agent Orchestration — supervisor-worker pattern, specialist agents, shared state, market map |
| `session24_agentic_reliability` | Session 24 | Production-Grade Agentic Systems — tracing, deterministic evaluation, failure handling, replay/debugging, architecture checklist |

---

## Two Pipelines: Offline and Online

Every RAG system has two distinct execution paths. Understanding this separation is fundamental to system design.

### Offline Pipeline (Indexing)

Runs **once** (or on document update). Not latency-sensitive.

```
data/*.txt → ingestion → chunking → embedding → FAISS index
```

This is a **batch job**. You pay the cost of embedding all documents upfront. The result is a searchable vector index stored in memory.

### Online Pipeline (Query)

Runs **per user query**. Latency-sensitive.

```
query → embed query → FAISS search → build prompt → LLM → answer
```

Only **one** embedding call (the query) and one LLM call per request. The FAISS search itself is sub-millisecond. This is why RAG scales — the expensive work is done offline.

---

## What's New in Session 7

Session 7 adds a **standalone RAG module** on top of the Session 4 gateway.

- **Document Ingestion**: Load `.txt` files from the `data/` folder
- **Chunking**: Compare whole-document retrieval vs chunked retrieval
- **Dense Embeddings**: sentence-transformers (`all-MiniLM-L6-v2`) — runs locally, no API key needed
- **FAISS Vector Store**: In-memory cosine-similarity search via normalized inner product
- **Grounded Answer Generation**: Retrieved context is fed to the existing LLM gateway
- **Playground Demo**: Run the full pipeline from the command line

---

## What's New in Session 8

Session 8 extends the RAG system into a **product-style Interview Prep Knowledge Assistant** that ingests from multiple source types.

### Why This Matters

Session 7 loaded `.txt` files with a flat `{source, text}` schema. That's fine for a demo but not how real systems work. Real data comes in different formats, from different sources, with different trust levels.

Session 8 demonstrates:

- **Multi-format ingestion**: Load markdown (`.md`) and PDF (`.pdf`) files
- **Unified document schema**: All sources normalize into a common `Document` structure with `source`, `source_type`, `company`, `page`, and `text`
- **Metadata-aware chunking**: Chunks carry their origin through the entire pipeline
- **Source-aware answers**: The LLM cites where each piece of information came from
- **Conflict resolution**: When public and private sources disagree, the system surfaces both

### Data Sources

| Source | Type | What It Contains |
|--------|------|------------------|
| 5 company `.md` files | Public | Interview prep guides for Amazon, Google, Microsoft, Adobe, Oracle — built from repo-inspired content + curated summaries |
| `company_hiring_updates_2025.pdf` | Private | Fictional 2025 hiring updates that intentionally conflict with public advice |

The public data is generated by `scripts/fetch_interview_data.py`, which fetches real interview experience link titles from [realabbas/big-companies-interview-questions](https://github.com/realabbas/big-companies-interview-questions) and enriches them with curated interview prep content.

The private PDF contains newer information (e.g., "Google reduced from 5 rounds to 3 in 2025") that overrides the public files — demonstrating why RAG matters when pretraining data is stale.

### New Dependencies

```
pypdf      # PDF text extraction
fpdf2      # PDF generation (for creating the private PDF)
```

### New Modules

| Module | Purpose |
|--------|---------|
| `app/rag/loaders.py` | Format-specific file loaders (markdown + PDF) |
| `app/rag/normalization.py` | Unified `Document` dataclass and normalizer |
| `app/rag/interview_pipeline.py` | Session 8 RAG pipeline |
| `app/rag/interview_playground.py` | Session 8 demo script |
| `scripts/fetch_interview_data.py` | Dataset preparation script |

### Session 7 Code Untouched

The Session 7 pipeline (`pipeline.py`, `playground.py`, `ingestion.py`) is fully preserved. Session 8 adds new modules alongside them.

---

## Project Structure

```
genai-fastapi-backend/
├── app/
│   ├── main.py                      ← FastAPI entry-point
│   ├── api/routes/
│   │   ├── health.py                ← GET  /health
│   │   └── chat.py                  ← POST /ai/chat
│   ├── core/
│   │   ├── config.py                ← Centralised configuration
│   │   └── logging.py               ← Standardized logging setup
│   ├── models/
│   │   ├── request_models.py        ← Pydantic request schemas
│   │   └── response_models.py       ← Pydantic response schemas
│   ├── providers/                   ← Session 4: Provider implementations
│   │   ├── base.py
│   │   ├── groq_provider.py
│   │   ├── openai_provider.py
│   │   └── anthropic_provider.py
│   ├── services/
│   │   ├── llm_gateway.py           ← Session 4: Request dispatcher
│   │   └── llm_service.py
│   ├── rag/
│   │   ├── ingestion.py             ← Session 7: Load .txt documents
│   │   ├── chunking.py              ← Session 7 + 8: Chunking strategies
│   │   ├── embedding.py             ← Session 7: HuggingFaceEmbedder
│   │   ├── vector_store.py          ← Session 7: FAISS index
│   │   ├── retriever.py             ← Session 7: Query + search
│   │   ├── prompt_builder.py        ← Session 7 + 8: Prompt construction
│   │   ├── pipeline.py              ← Session 7: RAGPipeline
│   │   ├── playground.py            ← Session 7: Demo entrypoint
│   │   ├── loaders.py               ← Session 8: Markdown + PDF loaders
│   │   ├── normalization.py         ← Session 8: Unified Document schema
│   │   ├── interview_pipeline.py    ← Session 8: InterviewRAGPipeline
│   │   └── interview_playground.py  ← Session 8: Demo entrypoint
│   └── agents/                      ← NEW: Agentic modules (Session 13+)
│       └── session13/
│           ├── tools.py             ← Session 13: Mock policy tools
│           ├── prompt.py            ← Session 13: Prompt builder
│           ├── parser.py            ← Session 13: ReAct output parser
│           ├── llm_caller.py        ← Session 13: CLI-safe Groq wrapper
│           ├── agent.py             ← Session 13: PolicyAgent (ReAct loop)
│           └── playground.py        ← Session 13: Demo entrypoint
│       └── session14/               ← NEW: Agent Reliability (Session 14)
│           ├── tools.py             ← Session 14: Reused tools + TOOL_SCHEMAS
│           ├── prompt.py            ← Session 14: JSON-first prompt + correction template
│           ├── parser.py            ← Session 14: JSON parser + validation layer
│           ├── agent.py             ← Session 14: ReliablePolicyAgent (upgraded loop)
│           └── playground.py        ← Session 14: Demo + --compare mode
├── data/                            ← Session 7: .txt sample documents
│   ├── hr_policy_expanded.txt
│   ├── onboarding_guide.txt
│   ├── product_manual_expanded.txt
│   ├── reimbursement_policy.txt
│   └── security_guidelines.txt
├── data/interview_prep/             ← Session 8: Interview prep data
│   ├── amazon.md
│   ├── google.md
│   ├── microsoft.md
│   ├── adobe.md
│   ├── oracle.md
│   └── company_hiring_updates_2025.pdf
├── scripts/
│   └── fetch_interview_data.py      ← Session 8: Dataset preparation
├── requirements.txt
└── .env.example
```

---

## Configuration

1. Copy `.env.example` to `.env`.
2. Fill in the API keys for the providers you wish to use:

```env
GROQ_API_KEY=gsk_...
OPENAI_API_KEY=sk-proj-...
ANTHROPIC_API_KEY=sk-ant-...
```

> **Note**: The embedding model runs locally — no API key needed for embeddings or FAISS retrieval. An LLM API key is only required for the final answer generation step.

---

## Getting Started (Students)

If you already have the repo cloned, fetch and switch to the Session 7 branch:

```bash
git fetch origin
git checkout feature/session-7-rag-foundations
```

If you don't have the repo yet:

```bash
git clone https://github.com/SHREY247/genai-fastapi-backend.git
cd genai-fastapi-backend
git checkout feature/session-7-rag-foundations
```

Then set up your environment:

```bash
python -m venv venv

# Activate virtual environment
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows

# Install all dependencies
pip install -r requirements.txt
```

Copy the environment file and add your API key(s):

```bash
cp .env.example .env
# Edit .env and fill in at least one provider key (e.g. GROQ_API_KEY)
```

You're ready — jump to **How to Run** below.

---

## How to Run

### 1. Activate Environment

```bash
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows
```

### 2. Run the FastAPI Server (Session 4)

```bash
uvicorn app.main:app --reload
```

Open `http://localhost:8000/docs` to test the multi-provider gateway via Swagger UI.

### 3. Run the RAG Playground (Session 7)

```bash
python -m app.rag.playground
```

This demonstrates:
1. **Step 1** — Retrieval without chunking (full-document baseline)
2. **Step 2** — Retrieval with chunking (improved precision, same query)
3. **Step 3** — Grounded LLM answers for 3 sample queries

### 4. Prepare Interview Data (Session 8)

```bash
python -m scripts.fetch_interview_data
```

This fetches link titles from the public GitHub repo, enriches them with curated interview prep content, and generates the private PDF. Output goes to `data/interview_prep/`.

### 5. Run the Interview Prep Playground (Session 8)

```bash
python -m app.rag.interview_playground
```

This demonstrates:
1. **Step 1** — Multi-source ingestion (5 markdown + 1 PDF)
2. **Step 2** — Public source retrieval (company-specific)
3. **Step 3** — Private source retrieval with LLM answer
4. **Step 4** — Conflict resolution (public vs private 2025 data)
5. **Step 5** — Cross-company query across private sources

---

## Supported LLM Providers

| Provider | Default Model |
|----------|---------------|
| Groq | `llama-3.3-70b-versatile` |
| OpenAI | `gpt-4o-mini` |
| Anthropic | `claude-3-5-sonnet-20240620` |

---

## Sample API Request (Session 4)

```json
{
  "provider": "openai",
  "prompt": "Explain vector databases in simple terms."
}
```

---

## Session 7 — Step-by-Step Demo Commands

Run these in order during the live demo. Each command is self-contained and can be copy-pasted directly into the terminal.

---

### Step 1 — Inspect the raw data
**Goal**: Know your corpus before building anything.

```bash
ls -la data/
```

**Expected**: 5 `.txt` files — HR policy, onboarding guide, product manual, reimbursement policy, security guidelines.

---

### Step 2 — Ingest the documents
**Goal**: Verify the ingestion layer is transparent — you see exactly what enters the system.

```bash
python -c "
from app.rag.ingestion import load_documents
docs = load_documents('data')
for d in docs:
    print(f'{d[\"source\"]:45s} {len(d[\"text\"]):>5} chars')
"
```

**Expected**: 5 documents loaded, sizes ranging from ~4,000 to ~9,600 characters. Notice `hr_policy_expanded.txt` is large — reimbursement information is buried deep inside broader policy text. This is by design.

---

### Step 3 — Chunking: see the retrieval resolution change
**Goal**: Understand that chunking defines the granularity of what can be retrieved.

```bash
python -c "
from app.rag.ingestion import load_documents
from app.rag.chunking import build_whole_document_records, build_chunks
docs = load_documents('data')
whole = build_whole_document_records(docs)
chunks = build_chunks(docs, chunk_size=200, overlap=30)
print('Whole-doc records:', len(whole))
print('Chunked records  :', len(chunks))
"
```

**Expected**:
```
Whole-doc records: 5
Chunked records  : 31
```

**Why this matters**: Chunking is the **single most important design decision** in a RAG system. It defines your retrieval resolution — the smallest unit that can be independently retrieved.

- **Too large** (whole-doc): retrieval returns everything, diluting relevance. Top-3 from 5 docs = 60% of corpus. That's not retrieval, that's a dump.
- **Too small** (10 words): individual chunks lose context, meaning is fragmented.
- **Right-sized** (~150–300 words with overlap): each chunk is a self-contained semantic unit. Top-3 from 31 chunks = focused, relevant context.

The overlap prevents information loss at chunk boundaries. A sentence split between two chunks is captured in both.

---

### Step 4 — Understand embeddings: text as vectors
**Goal**: See that text is projected into a 384-dimensional vector space where *meaning* defines proximity.

```bash
python -c "
from app.rag.embedding import HuggingFaceEmbedder
e = HuggingFaceEmbedder()
v = e.embed_query('hotel reimbursement limit')
print('Vector dimension:', len(v[0]))
print('First 5 values  :', v[0][:5].tolist())
"
```

**Expected**:
```
Vector dimension: 384
First 5 values  : [0.026..., 0.063..., -0.020..., 0.013..., -0.029...]
```

The exact values are irrelevant. What matters is the property these vectors have: `"hotel reimbursement limit"` and `"maximum accommodation rate per night"` will produce **nearby vectors** even though they share **zero words**. This is semantic similarity — the foundation of dense retrieval and the reason we use embeddings instead of keyword search.

The model (`all-MiniLM-L6-v2`) is a 22M-parameter transformer trained on millions of text pairs. It runs locally on CPU in milliseconds. No API key, no network call.

---

### Step 5 — THE PROOF: Why Chunking Wins

**Before you run this, predict the failure.**

Think about it: if you embed a 7,000-character HR policy document as a single vector, that vector represents *everything* — leave policies, performance reviews, reimbursement rules, and termination procedures all compressed into 384 numbers. When you search for "hotel reimbursement," the vector has to simultaneously represent all those topics. It will be a mediocre match for everything and an excellent match for nothing.

Now predict: will chunking fix this?

**Goal**: Confirm the prediction with real numbers.

```bash
python -c "
from app.rag.ingestion import load_documents
from app.rag.chunking import build_whole_document_records, build_chunks
from app.rag.embedding import HuggingFaceEmbedder
from app.rag.vector_store import FAISSVectorStore
from app.rag.retriever import Retriever

query = 'What is the maximum hotel reimbursement per night for domestic travel?'
embedder = HuggingFaceEmbedder()
docs = load_documents('data')

wr = build_whole_document_records(docs)
ws = FAISSVectorStore.from_embeddings(wr, embedder.embed_documents([r['text'] for r in wr]))
print('=== WHOLE DOC ===')
for r in Retriever(embedder, ws).retrieve(query, k=3):
    print(f'  {r[\"score\"]:.4f}  {r[\"source\"]:40s}  {r[\"chunk_id\"]}')

cr = build_chunks(docs, chunk_size=200, overlap=30)
cs = FAISSVectorStore.from_embeddings(cr, embedder.embed_documents([r['text'] for r in cr]))
print()
print('=== CHUNKED ===')
for r in Retriever(embedder, cs).retrieve(query, k=3):
    print(f'  {r[\"score\"]:.4f}  {r[\"source\"]:40s}  {r[\"chunk_id\"]}')
"
```

**Expected**:
```
=== WHOLE DOC ===
  0.5042  reimbursement_policy.txt                  doc-3
  0.1684  hr_policy_expanded.txt                    doc-0     ← noise
  0.1548  security_guidelines.txt                   doc-4     ← noise

=== CHUNKED ===
  0.5476  reimbursement_policy.txt                  chunk-1   ← relevant
  0.5042  reimbursement_policy.txt                  chunk-0   ← relevant
  0.4598  reimbursement_policy.txt                  chunk-2   ← relevant
```

**Analysis**:
- Whole-doc Rank 1 is correct, but Rank 2–3 are irrelevant. The LLM would receive security guidelines and HR code-of-conduct alongside reimbursement rules — guaranteed confusion.
- Chunked: all 3 results come from the correct file. Scores are tighter and higher. The LLM receives 3 focused paragraphs that directly answer the question.

**Why top-3 instead of top-1?** Retrieving a single result is brittle — the answer might span two chunks, or the best chunk might rank second due to embedding noise. Top-3 increases recall while keeping context small. This is a precision-recall tradeoff: too few results and you miss information, too many and you dilute the context. For this corpus and chunk size, `k=3` is the right balance.

---

### Retrieval Inspection Discipline

**Rule**: Never pass retrieval output blindly to the LLM.

Before every LLM call, inspect:
1. **Scores** — are they above a meaningful threshold? Scores below 0.3 are likely noise.
2. **Sources** — do the results come from the expected file(s)?
3. **Content** — does the preview text actually contain the answer?

Use `pipeline.inspect_retrieval(query)` to retrieve without calling the LLM. This is your debugging tool. If retrieval is wrong, the LLM answer *will* be wrong — no amount of prompt engineering will fix bad context.

---

### Step 6 — End-to-end: grounded LLM answers
**Goal**: Observe the full system — retrieval feeds the LLM, grounding prevents hallucination.

```bash
python -m app.rag.playground
```

**Expected**: Three queries answered with retrieved chunks printed before each answer. The LLM does not hallucinate — it quotes directly from retrieved content.

**Why grounded prompting works**: The prompt instructs the LLM to answer *only* from the provided context and to say "I don't know based on the provided documents" when the answer isn't present. This is not politeness — it's a hard constraint that exploits how attention mechanisms work. When context is placed before the question, the model attends to it preferentially. The explicit refusal instruction prevents the model from falling back to parametric memory when the context is insufficient.

---

### Step 7 — Bonus: answer any live audience question
**Goal**: Let the audience test the system with arbitrary queries.

```bash
python -c "
from app.rag.pipeline import RAGPipeline
p = RAGPipeline(provider='groq', data_dir='data', use_chunking=True)
results = p.inspect_retrieval('YOUR QUESTION HERE')
for r in results:
    print(r['source'], r['chunk_id'], round(r['score'], 4))
    print(r['text'][:200])
    print()
"
```

Replace `YOUR QUESTION HERE` with anything the audience asks.

---

## This Is Not Production

This system is designed for learning, not deployment. Know the gaps:

| Limitation | What production systems add |
|---|---|
| **No persistence** | Index is rebuilt from scratch on every run. Production uses persistent vector databases (Pinecone, Weaviate, pgvector). |
| **No re-ranking** | Results go directly from FAISS to the LLM. Production adds a cross-encoder re-ranker to refine relevance after retrieval. |
| **No hybrid search** | We use dense retrieval only. Production combines dense (semantic) + sparse (BM25/keyword) for robustness. |
| **No evaluation** | We eyeball results. Production measures recall@k, MRR, and answer faithfulness systematically. |
| **No streaming** | The LLM call blocks until complete. Production streams tokens for perceived latency reduction. |
| **Fixed chunk size** | One size for all documents. Production tunes per document type or uses semantic chunking. |

These are future sessions. Today's goal is to internalize the retrieval fundamentals that every production system builds on.

---

## Common Issues During Demo

| Issue | Cause | Fix |
|-------|-------|-----|
| `ModuleNotFoundError: faiss` | `faiss-cpu` not installed | `pip install faiss-cpu` |
| `ModuleNotFoundError: sentence_transformers` | Missing dependency | `pip install sentence-transformers` |
| `GROQ_API_KEY is not configured` | `.env` not set up | `cp .env.example .env` then add key |
| Low similarity scores across all results | Query too vague or no matching content | Try a more specific query; check `data/` files |
| All top-3 results from wrong file | Chunking not enabled | Confirm `use_chunking=True` in pipeline |
| `FileNotFoundError: data/` | Running from wrong directory | Run all commands from repo root |
| Model download hangs | Slow network / HF Hub rate limit | Pre-download before class: run Step 4 once; model caches in `~/.cache/huggingface/` |

---

## Core Insight

> **RAG is a retrieval problem disguised as a generation problem.**
>
> Most teams debug the LLM when the answer is wrong. The fix is almost always in the retrieval layer — better chunking, better embeddings, better scoring. Fix retrieval first. The generation will follow.

---

## Session 8 — Advanced Demo Commands

These commands demonstrate the **Session 8** upgrades: multi-source ingestion (.md + .pdf), metadata-aware retrieval, and conflict resolution.

### Ingestion & Normalization
```bash
python -c "
from app.rag.loaders import load_directory
from app.rag.normalization import normalize_documents
docs = load_directory('data/interview_prep')
normalized = normalize_documents(docs)
for d in normalized:
    print(f'[{d.source_type:11}] {d.company:10} | {d.source[:30]:30} | {len(d.text)} chars')
"
```

### Metadata-Aware Retrieval (The Citation Layer)
```bash
python -c "
from app.rag.interview_pipeline import InterviewRAGPipeline
p = InterviewRAGPipeline(data_dir='data/interview_prep')
query = 'How many rounds does Google have?'
results = p.inspect_retrieval(query, top_k=3)
for r in results:
    label = 'PRIVATE' if 'private' in r['source_type'] else 'PUBLIC'
    page = f'p.{r[\"page\"]}' if r.get('page') else 'N/A'
    print(f'[{label}] {r[\"company\"]:10} | {r[\"source\"]:25} | {page:5} | Score: {r[\"score\"]:.4f}')
"
```

---

## Session 9 — Framework Demo Commands

Compare how **LlamaIndex** and **LangChain** compress the Session 8 pipeline.

### Step 1 — The Full 4-Step Playground
**Goal**: Run the modular walkthrough (Manual → LlamaIndex → LangChain → Table).
```bash
python -m app.rag.session9_playground
```

### Step 2 — Standalone LlamaIndex (Index-Centric)
**Goal**: Show a complete RAG result in ~3 lines of logic.
```bash
python -c "
from app.rag.session9_llamaindex_pipeline import LlamaIndexPipeline
p = LlamaIndexPipeline(data_dir='data/interview_prep')
print('\nANSWER (LlamaIndex):', p.query('What data structures are common at Amazon?'))
"
```

### Step 3 — Standalone LangChain (Chain-Centric)
**Goal**: Show LangChain's structured return (Answer + Sources).
```bash
python -c "
from app.rag.session9_langchain_pipeline import LangChainPipeline
p = LangChainPipeline(data_dir='data/interview_prep')
res = p.query('Which companies added AI assessments in 2025?')
print('\nANSWER (LangChain):', res['answer'])
print('SOURCES:', res['sources'])
"
```

### Step 4 — Three-Way Head-to-Head Comparison
**Goal**: Direct comparison of answer quality and source visibility.
```bash
python -c "
from app.rag.session9_comparison import compare_answers
from app.rag.interview_pipeline import InterviewRAGPipeline
from app.rag.session9_llamaindex_pipeline import LlamaIndexPipeline
from app.rag.session9_langchain_pipeline import LangChainPipeline

m = InterviewRAGPipeline(provider='groq', data_dir='data/interview_prep')
li = LlamaIndexPipeline(data_dir='data/interview_prep')
lc = LangChainPipeline(data_dir='data/interview_prep')

compare_answers('Has Microsoft changed its interview format for 2025?', m, li, lc)
"
```

### Conceptual Positioning

> **LlamaIndex** — best for document-centric indexing pipelines and structured retrieval.
>
> **LangChain** — best for chain composition, tool integration, and orchestration.

---

## What's New in Session 10

Session 10 introduces a **modular, multi-signal retrieval system** that fixes the failure modes of pure vector retrieval.

### The Problem Session 10 Solves

Vector retrieval alone fails on two important query types:
- **Keyword-heavy queries** — "Oracle OCI cloud interview" → vectors miss exact name matches
- **Vague/ambiguous queries** — "Tell me about the rounds" → no retriever can help if the query is bad

### The Solution: Three Retrieval Strategies + Query Rewriting

```
Query ──┬── Vector   (semantic meaning — existing FAISS pipeline)
        ├── BM25     (keyword match — new, no GPU required)
        └── Hybrid   (fused vector + BM25 scores)
           └── + Query Rewrite (LLM expands vague intent before retrieval)
```

### New Modules

| Module | Purpose |
|--------|---------|
| `app/rag/session10/retrieval_strategies/vector.py` | Wraps existing FAISS as a Session 10 retriever |
| `app/rag/session10/retrieval_strategies/bm25.py` | BM25 keyword retriever with custom tokenizer |
| `app/rag/session10/retrieval_strategies/hybrid.py` | Fuses vector + BM25 via weighted normalized scores |
| `app/rag/session10/scoring.py` | Min-max score normalization (demo-friendly) |
| `app/rag/session10/query_rewriter.py` | LLM-assisted pre-retrieval query rewriting |
| `app/rag/session10/pipeline.py` | `Session10Pipeline` — pluggable, single-query runner |
| `app/rag/session10/comparison.py` | Runs same query across all 4 modes, shows latency breakdown |
| `app/rag/session10/failure_cases.py` | 8 curated failure cases that expose retrieval weaknesses |
| `app/rag/session10/playground.py` | Demo entry-point (`--demo`, `--failures`, `--interactive`, `--no-answers`) |

### New Dependency

```
rank-bm25   # BM25 keyword retrieval
```

### Session 9 Code Untouched

All Session 9 modules (`session9_llamaindex_pipeline.py`, `session9_langchain_pipeline.py`, `session9_comparison.py`, `session9_playground.py`) are fully preserved. Session 10 is contained entirely within `app/rag/session10/`.

---

## Session 10 — Demo Commands

These commands demonstrate the **Session 10** multi-signal retrieval system. Run them from the repo root in order.

### Step 1 — Check out the branch and install new dependency

```bash
git checkout session10_retrieval_optimization
pip install rank-bm25
```

### Step 2 — BM25: keyword retrieval on a specific-name query

**Goal**: Show that BM25 matches exact tokens where vector retrieval struggles.

```bash
python -c "
from app.rag.session10.retrieval_strategies.bm25 import BM25Retriever
r = BM25Retriever(data_dir='data/interview_prep')
results = r.retrieve('Oracle OCI cloud', top_k=3)
for x in results:
    print(f'{x[\"chunk_id\"]:15s} {x[\"source\"]:40s} score={x[\"score\"]:.2f}')
"
```

**Expected**: Oracle and OCI-specific chunks rank at the top. Score for the Oracle PDF chunk is significantly higher than the rest.

---

### Step 3 — Compare all three strategies on the same query

**Goal**: Show how the same query produces different rankings under Vector vs BM25 vs Hybrid.

```bash
python -c "
from app.rag.session10.retrieval_strategies import VectorRetriever, BM25Retriever, HybridRetriever
vec = VectorRetriever(data_dir='data/interview_prep')
bm = BM25Retriever.from_records(vec.records)
hyb = HybridRetriever(vec, bm, alpha=0.5, beta=0.5)

print('=== VECTOR ===')
for r in vec.retrieve('Oracle OCI cloud interview', top_k=3):
    print(f'  {r[\"chunk_id\"]:12s} score={r[\"score\"]:.3f} source={r[\"source\"]}')

print()
print('=== HYBRID ===')
for r in hyb.retrieve('Oracle OCI cloud interview', top_k=3):
    print(f'  {r[\"chunk_id\"]:12s} score={r[\"score\"]:.3f} (vec_norm={r[\"vec_norm\"]:.3f}, bm25_norm={r[\"bm25_norm\"]:.3f})')
"
```

**Expected**: Hybrid chunk-11 (OCI PDF) gets `score=1.000` because both vector and BM25 rank it first — it appears in both result sets and gets the combined score.

---

### Step 4 — Query rewriting: before vs after

**Goal**: Show how LLM rewriting expands vague intent into retrieval-friendly form.

```bash
python -c "
from app.rag.session10.query_rewriter import rewrite_and_show
rewrite_and_show('Tell me about the rounds')
rewrite_and_show('amazon interview')
rewrite_and_show('Oracle OCI cloud interview questions')
"
```

**Expected**:
```
[QueryRewriter] Original : "Tell me about the rounds"
[QueryRewriter] Rewritten: "What are the typical interview rounds involved in the hiring process?" [CHANGED]

[QueryRewriter] Original : "amazon interview"
[QueryRewriter] Rewritten: "Amazon interview process." [CHANGED]

[QueryRewriter] Original : "Oracle OCI cloud interview questions"
[QueryRewriter] Rewritten: "OCI cloud interview process and commonly asked questions" [CHANGED]
```

Note: The last query barely changed — it was already specific. A good rewriter knows when to leave things alone.

---

### Step 5 — Full playground: all strategies, all demo queries

**Goal**: Run all 3 demo queries across all 4 modes (Vector, BM25, Hybrid, Hybrid+Rewrite) with a latency breakdown per phase.

```bash
# Fast mode — skip LLM answer generation, shows retrieval comparison only
python -m app.rag.session10.playground --no-answers

# Full mode — generates LLM answers (requires GROQ_API_KEY)
python -m app.rag.session10.playground
```

**Expected latency pattern** (retrieval is fast — the LLM call dominates):
```
Strategy              Rewrite  Retrieval   Answer    Total
--------------------  -------  ---------  -------  ------
vector                      0          7      700+    700+
bm25                        0          0      700+    700+
hybrid                      0         21      700+    700+
hybrid_rewrite            300         12      700+   1000+
```

**Key teaching point**: Retrieval (the thing we optimize) takes <25ms. The LLM answer generates in 700ms+. Every optimization in this session improves *quality*, not speed.

---

### Step 6 — Failure case analysis

**Goal**: Run all 8 pre-defined failure cases that expose specific retrieval weaknesses.

```bash
python -m app.rag.session10.playground --failures --no-answers
```

Each case is annotated with `failure_type` (which strategy fails) and `best_strategy` (which one wins) — useful for classroom discussion.

---

### Step 7 — Interactive mode

**Goal**: Let students try their own queries against all strategies in real time.

```bash
python -m app.rag.session10.playground --interactive --no-answers
```

Enter any query at the prompt. Type `quit` to exit.

---

## Session 10 — In-Class Live Demo Commands

These are the **exact commands** run during each Act of the 90-minute session, in execution order.

### Act 2 — BM25 keyword retrieval (run at ~0:20)

```bash
python -c "
from app.rag.session10.retrieval_strategies.bm25 import BM25Retriever
r = BM25Retriever(data_dir='data/interview_prep')
results = r.retrieve('Oracle OCI cloud', top_k=3)
for x in results:
    print(f'{x[\"chunk_id\"]:10s} {x[\"source\"]:40s} score={x[\"score\"]:.2f}')
"
```

**Expected**:
```
chunk-11   company_hiring_updates_2025.pdf          score=8.51
chunk-20   oracle.md                                score=3.13
chunk-19   oracle.md                                score=2.77
```

---

### Act 3 — Hybrid retrieval with sub-scores (run at ~0:40)

```bash
python -c "
from app.rag.session10.retrieval_strategies import VectorRetriever, BM25Retriever, HybridRetriever
vec = VectorRetriever(data_dir='data/interview_prep')
bm = BM25Retriever.from_records(vec.records)
hyb = HybridRetriever(vec, bm, alpha=0.5, beta=0.5)
for r in hyb.retrieve('Oracle OCI cloud interview', top_k=3):
    print(f'{r[\"chunk_id\"]:10s} score={r[\"score\"]:.3f} (vec_norm={r[\"vec_norm\"]:.3f}, bm25_norm={r[\"bm25_norm\"]:.3f})')
"
```

**Expected**:
```
chunk-11   score=1.000 (vec_norm=1.000, bm25_norm=1.000)
chunk-20   score=0.387 (vec_norm=0.448, bm25_norm=0.326)
chunk-18   score=0.294 (vec_norm=0.461, bm25_norm=0.126)
```

Teaching point: chunk-11 scores `1.000` because it ranked #1 in **both** retrievers. That's the power of hybrid fusion.

---

### Act 4 — Query rewriting (run at ~1:00)

```bash
python -c "
from app.rag.session10.query_rewriter import rewrite_and_show
rewrite_and_show('Tell me about the rounds')
rewrite_and_show('amazon interview')
rewrite_and_show('What about 2025?')
rewrite_and_show('Oracle OCI cloud interview questions')
"
```

**Expected**:
```
[QueryRewriter] Original : "Tell me about the rounds"
[QueryRewriter] Rewritten: "What are the typical interview rounds involved in the hiring process?" [CHANGED]

[QueryRewriter] Original : "amazon interview"
[QueryRewriter] Rewritten: "Amazon interview process." [CHANGED]

[QueryRewriter] Original : "What about 2025?"
[QueryRewriter] Rewritten: "What changes have occurred in interview processes in 2025?" [CHANGED]

[QueryRewriter] Original : "Oracle OCI cloud interview questions"
[QueryRewriter] Rewritten: "OCI cloud interview process and commonly asked questions" [CHANGED]
```

Teaching point: the last query barely changed — it was already specific. A good rewriter knows when to leave things alone.

---

### Act 5 — Full playground (run at ~1:07)

```bash
# Retrieval-only comparison (faster, no LLM keys needed)
python -m app.rag.session10.playground --no-answers

# Full run with LLM answers
python -m app.rag.session10.playground

# All 8 failure cases
python -m app.rag.session10.playground --failures --no-answers

# Interactive — students type their own queries
python -m app.rag.session10.playground --interactive --no-answers
```

**Expected latency table** from `--no-answers` run:
```
Strategy              Rewrite  Retrieval   Answer    Total
--------------------  -------  ---------  -------  ------
vector                      0          7        0        7
bm25                        0          0        0        0
hybrid                      0         21        0       21
hybrid_rewrite            333         12        0      345
```

Teaching point: retrieval takes <25ms. Everything you optimize in Session 10 is about **quality**, not speed.

---

## Session 10 — The "Vector Fails" Classroom Demo

Use **`"Bar Raiser veto power"`** to show the three-stage story in a single query:
Vector fails → BM25 wins → Hybrid is best.

> **Why this query?** "Bar Raiser" is an Amazon-specific term. The embedding model has no special semantic fingerprint for it — so vector scores collapse below 0.2. But BM25 finds the exact tokens `bar`, `raiser`, `veto`, `power` directly in `amazon.md`.

```bash
python -c "
from app.rag.session10.retrieval_strategies import VectorRetriever, BM25Retriever, HybridRetriever

vec = VectorRetriever(data_dir='data/interview_prep')
bm  = BM25Retriever.from_records(vec.records)
hyb = HybridRetriever(vec, bm, alpha=0.5, beta=0.5)

q = 'Bar Raiser veto power'
print(f'QUERY: {q!r}')

print()
print('=== VECTOR (FAILS) ===')
for r in vec.retrieve(q, top_k=3):
    print(f'  {r[\"chunk_id\"]:10s}  {r[\"source\"]:40s}  score={r[\"score\"]:.3f}')

print()
print('=== BM25 (WINS) ===')
for r in bm.retrieve(q, top_k=3):
    print(f'  {r[\"chunk_id\"]:10s}  {r[\"source\"]:40s}  score={r[\"score\"]:.2f}')

print()
print('=== HYBRID (BEST) ===')
for r in hyb.retrieve(q, top_k=3):
    print(f'  {r[\"chunk_id\"]:10s}  {r[\"source\"]:40s}  score={r[\"score\"]:.3f}  (vec={r[\"vec_norm\"]:.3f}, bm25={r[\"bm25_norm\"]:.3f})')
" 2>/dev/null
```

**Verified output** (captured 2026-03-31):
```
QUERY: 'Bar Raiser veto power'

=== VECTOR (FAILS) ===
  chunk-7     company_hiring_updates_2025.pdf   score=0.171   ← below noise threshold
  chunk-4     amazon.md                         score=0.161   ← right source, weak signal
  chunk-12    company_hiring_updates_2025.pdf   score=0.129   ← wrong

=== BM25 (WINS) ===
  chunk-3     amazon.md                         score=8.68    ← direct hit on "Bar Raiser has veto power"
  chunk-4     amazon.md                         score=6.18    ← also amazon
  chunk-7     company_hiring_updates_2025.pdf   score=5.09    ← amazon update in PDF

=== HYBRID (BEST) ===
  chunk-4     amazon.md                         score=0.819   (vec=0.926, bm25=0.712)
  chunk-7     company_hiring_updates_2025.pdf   score=0.793   (vec=1.000, bm25=0.587)
  chunk-3     amazon.md                         score=0.504   (vec=0.009, bm25=1.000)
```

### What to say at each stage:

| Stage | Scores | What it tells the class |
|-------|--------|------------------------|
| **Vector** | 0.17, 0.16, 0.13 | "Everything below 0.3 is noise. The model doesn't know 'Bar Raiser' is Amazon-specific." |
| **BM25** | 8.68, 6.18, 5.09 | "50x stronger signal. The tokens `bar`, `raiser`, `veto`, `power` exist word-for-word in the Amazon chunk." |
| **Hybrid** | 0.82, 0.79, 0.50 | "Both signals agree on the top chunks — they fuse to produce the cleanest ranking." |

> **Bonus**: Run `"OCI hands-on cloud deployment exercise"` for an even more extreme gap — BM25 scores **14.37** vs vector's **0.49** (30x difference).

---

## Session 11 — RAG Evaluation & Observability

Session 11 introduces the **measurement layer** that turns RAG experimentation into engineering.

### Why This Matters

Session 10 taught us *how* to retrieve better. Session 11 teaches us how to *prove* it. We move away from "vibe checks" (eyeballing single results) toward systematic evaluation across datasets.

### New Modules

| Module | Purpose |
|--------|---------|
| `app/rag/session11/observability.py` | Pipeline runner with stage-by-stage debug logging |
| `app/rag/session11/evaluator.py` | Basic metrics (Source Coverage, Context Hit Rate) |
| `app/rag/session11/ragas_eval.py` | RAGAS integration for AI-powered evaluation |
| `app/rag/session11/comparison.py` | Side-by-side strategy comparison across datasets |
| `app/rag/session11/playground.py` | Master demo runner with `--observe`, `--compare`, and `--eval` modes |

### New Dependencies

```bash
ragas      # AI-powered RAG evaluation
datasets   # HuggingFace datasets for RAGAS input
```

---

## Session 11 — Demo Commands

These commands are designed for **live classroom safety**. They use the `--no-answers` flag to skip LLM calls for answers, avoiding 429 rate limits while still showing retrieval quality metrics.

### Step 1 — Observability: Look inside the black box
**Goal**: See every stage of the pipeline (Rewrite -> Retrieval -> Prompt).
```bash
python -m app.rag.session11.playground --observe --no-answers
```

### Step 2 — Comparison: Side-by-side strategies
**Goal**: Show how the same query gets different chunks from different retrievers.
```bash
python -m app.rag.session11.playground --compare --no-answers
```

### Step 3 — Evaluation: Scoring the dataset
**Goal**: Run a 10-question evaluation and see the final score table.
```bash
python -m app.rag.session11.playground --eval --no-answers
```

### Step 4 — End-to-End Proof (Requires API Key)
**Goal**: Show a complete grounded answer with debug observability.
```bash
python -m app.rag.session11.playground --observe
```
*Note: This command will call the LLM for the final answer. Use sparingly.*

---

## What's New in Session 13

Session 13 marks the **architectural shift** from RAG systems to agentic systems.

### The Core Question

Sessions 7–12 built retrieval pipelines that answer a single question in one pass:
```
Query → Retrieve → LLM → Answer
```

But what if the task requires multiple steps? What if the system needs to **decide** what to do, **act**, observe the result, and **decide again**?

> Session 13 teaches exactly that:
> **An agent is a control loop, not a single LLM call.**

### What Changes Architecturally

| RAG (Sessions 7–12) | Agent (Session 13) |
|---------------------|--------------------|
| Always retrieves | Decides whether to retrieve |
| One LLM call per query | Multiple LLM calls per task |
| Tools = retriever only | Tools = any Python function |
| No iteration | Iterates until task is solved |
| Deterministic flow | Dynamic, goal-directed flow |

### No New Frameworks

This session uses **zero new dependencies**. The agent loop is 100% hand-rolled Python — no LangChain agents, no CrewAI, no AutoGen. The goal is to teach the mechanics, not the abstractions.

### Domain: Leave / Policy Assistant (Acme Corp)

The agent answers leave and HR policy questions:
- Simple: *"What is the annual leave policy?"*
- Eligibility check: *"Can EMP-1001 take 3 more days?"*
- Multi-step: *"Check eligibility and draft an email to the manager."*

This domain is classroom-safe, connects to the `hr_policy_expanded.txt` data from Session 7, and naturally shows the exact point where a one-shot answer system is not enough.

### New Modules

| File | Purpose |
|------|---------|
| `app/agents/session13/tools.py` | 3 mock tools: `get_policy_info`, `check_leave_eligibility`, `draft_leave_email` |
| `app/agents/session13/prompt.py` | Builds the full ReAct prompt (system + scratchpad + goal) |
| `app/agents/session13/parser.py` | Parses LLM output into `action`, `final`, or `error` |
| `app/agents/session13/llm_caller.py` | Standalone Groq caller (no FastAPI dependency) |
| `app/agents/session13/agent.py` | `PolicyAgent`: the ReAct control loop |
| `app/agents/session13/playground.py` | Entry point: curated demos + `--query` mode |

### No Changes to app/rag/

The Session 13 agent lives entirely in `app/agents/`. The existing RAG pipeline is completely untouched.

---

## Session 13 — Getting Started (Students)

Everything you need to go from zero to running the agent playground.

### Step 1 — Get the branch

**If you already have the repo cloned:**
```bash
git fetch origin
git checkout session13-agentic-foundations
```

**If you are cloning for the first time:**
```bash
git clone https://github.com/SHREY247/genai-fastapi-backend.git
cd genai-fastapi-backend
git checkout session13-agentic-foundations
```

---

### Step 2 — Set up your environment

```bash
# Create and activate virtual environment
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows

# Install dependencies (same requirements.txt as all prior sessions)
pip install -r requirements.txt
```

---

### Step 3 — Configure your API key

```bash
cp .env.example .env
# Open .env and fill in your Groq API key:
#   GROQ_API_KEY=gsk_...
```

> The agent uses `GROQ_MODEL` from `.env` (default: `llama-3.3-70b-versatile`).
> No other API key is needed for Session 13.

---

### Step 4 — Verify imports (no API key needed)

Run this before the live session to confirm the module loads correctly:

```bash
python -c "from app.agents.session13 import tools, parser, prompt, llm_caller, agent; print('Session 13 imports OK')"
```

**Expected:**
```
Session 13 imports OK
```

If this fails, check that you are in the repo root and the virtual environment is active.

---

### Step 5 — Inspect the tools (no API key needed)

See the mock tools in action before touching the agent:

```bash
python -c "
from app.agents.session13.tools import get_policy_info, check_leave_eligibility, TOOL_REGISTRY
import json

# What does the policy object look like?
print('=== Annual Leave Policy ===')
print(json.dumps(get_policy_info('annual_leave'), indent=2))

# Run the eligibility check — policy-driven internally
print()
print('=== Eligibility: EMP-1001, 3 days ===')
print(json.dumps(check_leave_eligibility('EMP-1001', 3), indent=2))

print()
print('Available tools:', list(TOOL_REGISTRY.keys()))
"
```

**Expected (key fields):**
```
=== Annual Leave Policy ===
{
  "policy_type": "annual_leave",
  "annual_cap_days": 18,
  ...
}

=== Eligibility: EMP-1001, 3 days ===
{
  "employee_id": "EMP-1001",
  "annual_leave_taken": 15,
  "annual_leave_cap": 18,
  "requested_days": 3,
  "remaining_after_request": 0,
  "eligible": true,
  "reason": "Request is within the annual leave cap. 0 day(s) will remain."
}

Available tools: ['get_policy_info', 'check_leave_eligibility', 'draft_leave_email']
```

**Teaching point**: Tools are just Python functions. The agent calls them by name — no framework, no magic.

---

### Step 6 — Run the curated demo (3 examples)

```bash
python -m app.agents.session13.playground
```

This runs three pre-defined examples that build in complexity:

| Demo | Goal | Tools Used | Agent Steps |
|------|------|-----------|-------------|
| A — Simple lookup | "What is the annual leave policy?" | `get_policy_info` | 1 |
| B — Eligibility check | "Can EMP-1001 take 3 more days?" | `check_leave_eligibility` | 1 |
| C — Multi-step | Check eligibility + draft email if eligible | `check_leave_eligibility` → `draft_leave_email` | 2 |

**What you will see per example:**
```
======================================================================
  AGENT GOAL: What is the annual leave policy at Acme Corp?
======================================================================

  --- Iteration 1 / 6 ---

  [THOUGHT]
    The user wants to know the annual leave policy.
    I should call get_policy_info with policy_type = "annual_leave".

  [ACTION]
    get_policy_info
      Input: {"policy_type": "annual_leave"}

  [OBSERVATION]
    {"annual_cap_days": 18, "accrual": "Accrued monthly...", ...}

  --- Iteration 2 / 6 ---

  [FINAL ANSWER]
    Acme Corp employees accrue 18 days of paid annual leave per year...
```

**Key teaching moment**: Point to the iteration counter. The agent called the LLM twice — once to decide the tool, once to form the final answer. That's the loop students need to understand.

---

### Step 7 — Ask your own question (ad-hoc mode)

```bash
# Single custom query
python -m app.agents.session13.playground --query "What is the sick leave policy?"

python -m app.agents.session13.playground --query "Can EMP-1002 take 10 more days of annual leave?"

python -m app.agents.session13.playground --query "What is the paternity leave duration?"
```

This lets students ask live questions during class. The agent reasoning trace is printed for every query.

---

### Step 8 — Run the agent programmatically (for live explanation)

Useful when you want to explain a single step at a time in the REPL:

```bash
python -c "
from app.agents.session13.agent import PolicyAgent

agent = PolicyAgent(max_iterations=6)
result = agent.run('Can EMP-1001 take 3 more days of annual leave?')

print()
print('Iterations used:', result['iterations'])
print('Success        :', result['success'])
print('Final answer   :', result['answer'])
"
```

**Expected:**
```
Iterations used: 2
Success        : True
Final answer   : Yes, EMP-1001 can take 3 more days. They have used 15 of
                 their 18-day annual PTO cap...
```

---

### Step 9 — Inspect the parser directly (no API key needed)

Show students how the parser converts raw LLM text into structured steps:

```bash
python -c "
from app.agents.session13.parser import parse_llm_output
import json

# Simulates a normal tool-call response from the LLM
action_response = '''Thought: I need to check the policy first.
Action: get_policy_info
Action Input: {\"policy_type\": \"annual_leave\"}'''

# Simulates a final answer
final_response = 'Final Answer: The annual leave cap is 18 days per year.'

print('=== Parsed tool call ===')
print(json.dumps(parse_llm_output(action_response), indent=2))

print()
print('=== Parsed final answer ===')
print(json.dumps(parse_llm_output(final_response), indent=2))
"
```

**Expected:**
```
=== Parsed tool call ===
{
  "type": "action",
  "tool": "get_policy_info",
  "input": {"policy_type": "annual_leave"}
}

=== Parsed final answer ===
{
  "type": "final",
  "answer": "The annual leave cap is 18 days per year."
}
```

**Teaching point**: The parser is the bridge between the LLM's text output and the agent's Python logic. It's intentionally simple — just string operations and a JSON parse.

---

## Session 13 — Common Issues

| Issue | Cause | Fix |
|-------|-------|-----|
| `GROQ_API_KEY is not set` | `.env` not configured | `cp .env.example .env` then add key |
| `Rate limit reached` (429) | Groq free-tier TPM limit | Wait ~60s between runs. The demo has a 5s auto-retry. |
| `ModuleNotFoundError: app` | Running from wrong directory | Always run from repo root: `cd genai-fastapi-backend` |
| Agent loops without answer | LLM not following format | Check your `GROQ_MODEL` in `.env`. `llama-3.3-70b-versatile` is recommended. |
| Parser returns `error` type | Malformed LLM output | The agent counts consecutive failures and exits after 2 — check the printed reason. |

---

## Session 13 — Architecture Diagram

```
User Goal
    │
    ▼
 ┌─────────────────────────────────────────┐
 │           PolicyAgent.run()             │
 │                                         │
 │  ┌─────────────────────────────────┐    │
 │  │  1. build_prompt()              │    │
 │  │     goal + scratchpad           │    │
 │  └────────────┬────────────────────┘    │
 │               │                         │
 │  ┌────────────▼────────────────────┐    │
 │  │  2. AgentLLMCaller.generate()   │    │
 │  │     Groq API (temperature=0)    │    │
 │  └────────────┬────────────────────┘    │
 │               │                         │
 │  ┌────────────▼────────────────────┐    │
 │  │  3. parse_llm_output()          │    │
 │  │     "action" / "final" / "error"│    │
 │  └────────────┬────────────────────┘    │
 │               │                         │
 │      ┌────────┴────────┐                │
 │      ▼                 ▼                │
 │  [action]          [final]              │
 │  Tool lookup       Return answer        │
 │  Execute tool      ─────────────────────┼─► Answer
 │  Append obs.                            │
 │  Loop again                             │
 └─────────────────────────────────────────┘

Max iterations: 6  |  Consecutive failure limit: 2
```

---

## Session 13 — Key Takeaways for Students

1. **An agent is a loop** — not a single LLM call. The loop is the agent.
2. **Tools are plain Python functions** — the LLM decides which to call, but Python executes them.
3. **The scratchpad is working memory** — Thought + Action + Observation accumulates across iterations.
4. **Safety = budgets** — `max_iterations` and `consecutive_failures` prevent runaway loops.
5. **Architecture boundary** — `app/agents/` is completely separate from `app/rag/`. These are different system archetypes, not the same pipeline with a flag flipped.

---

## Session 13 — In-Class Demo Commands

Run these in order during the live session. Each builds on the previous.

### Step 1 — Inspect a tool directly (no API key needed)

**Goal**: Show that a tool is just a Python function returning structured data.

```bash
python -c "
from app.agents.session13.tools import get_policy_info
import json
print(json.dumps(get_policy_info('annual_leave'), indent=2))
"
```

**Expected**: Full policy object — `annual_cap_days: 18`, accrual, carry-over, notice rules.

---

### Step 2 — Test the parser directly (no API key needed)

**Goal**: Show how the parser converts raw LLM text into a structured action.

```bash
python -c "
from app.agents.session13.parser import parse_llm_output
import json
raw = '''Thought: I need to check the policy.
Action: get_policy_info
Action Input: {\"policy_type\": \"annual_leave\"}'''
print(json.dumps(parse_llm_output(raw), indent=2))
"
```

**Expected**: `{"type": "action", "tool": "get_policy_info", "input": {"policy_type": "annual_leave"}}`

---

### Step 3 — Demo A: Simple policy lookup

**Goal**: One tool call. Watch the agent decide which tool to use, call it, and compose the answer.

```bash
python -m app.agents.session13.playground --query "What is the annual leave policy at Acme Corp?"
```

**Expected**: `FINAL ANSWER` in 2 iterations. The agent called `get_policy_info` once, then synthesised the answer.

---

### Step 4 — Demo B: Eligibility check (eligible)

**Goal**: Policy-driven decision. The tool applies the cap rule internally.

```bash
python -m app.agents.session13.playground --query "Employee EMP-1001 has already taken 15 days of annual leave. Can they take 3 more days?"
```

**Expected**: `eligible: true`. 15 + 3 = 18 = cap. 0 days remaining after request.

---

### Step 5 — Demo B: Eligibility check (ineligible — contrast)

**Goal**: Same tool, different employee. Show the policy logic correctly rejects the request.

```bash
python -m app.agents.session13.playground --query "Employee EMP-1003 wants 3 more days of annual leave. Are they eligible?"
```

**Expected**: `eligible: false`. EMP-1003 has already used all 18 days.

---

### Step 6 — Demo C: Multi-step chain (eligibility + email)

**Goal**: Two tools, conditional. The agent reads the eligibility result and then decides to draft an email.

```bash
python -m app.agents.session13.playground --query "Employee EMP-1001 has taken 15 days. Check if they can take 3 more days of annual leave. If eligible, draft a formal leave request email to their manager. The reason is a family vacation."
```

**Expected**: 3 iterations — `check_leave_eligibility` → `draft_leave_email` → `FINAL ANSWER`.
The agent extracts `employee_name` and `manager_name` from the first observation and passes them to the second tool automatically.

---

### Step 7 — Ad-hoc query (any question)

```bash
python -m app.agents.session13.playground --query "What is the sick leave policy?"
python -m app.agents.session13.playground --query "Can EMP-1002 take 5 more days of annual leave?"
```

Replace the query with any question about Acme Corp leave policies.

---

## What's New in Session 14

Session 14 is the **reliability upgrade** for the Session 13 agent.

### The Core Question

Session 13 proved that an agent *works*. But does it *fail safely*?

> Session 14 teaches exactly that:
> **A reliable agent behaves predictably and fails gracefully.**

### What Changes from Session 13

| Session 13 | Session 14 |
|---|---|
| Free-text output (`Thought: / Action: / Action Input:`) | Strict JSON objects (`{"type": "action", ...}`) |
| String-matching parser (partition-based) | JSON-first parser with text fallback |
| No pre-call validation | Schema-based validation before tool dispatch |
| Crash or loop on bad format | Retry with correction prompt (bounded: 2 retries) |
| Basic consecutive failure counter | Separate format-error vs tool-error tracking |
| Simple result dict `{answer, steps, iterations, success}` | Adds `total_llm_calls`, `termination_reason` |
| Tool descriptions only in prompt text | Machine-readable `TOOL_SCHEMAS` for validation |

### No New Dependencies

Like Session 13, this session uses **zero new dependencies**. The only change is smarter Python.

### Domain: Same Leave / Policy Assistant

Same 3 tools, same mock data, same Acme Corp employees. The domain didn't change — the *reliability* did.

### New Modules

| File | Purpose |
|------|---------|
| `app/agents/session14/tools.py` | Reused tools from S13 + new `TOOL_SCHEMAS` for validation |
| `app/agents/session14/prompt.py` | JSON-first prompt template + correction prompt for retries |
| `app/agents/session14/parser.py` | JSON parser + validation layer (fields, types, tool existence) |
| `app/agents/session14/agent.py` | `ReliablePolicyAgent`: upgraded loop with retry/fallback/observability |
| `app/agents/session14/playground.py` | Entry point: curated demos + `--query` + `--compare` mode |

### No Changes to Session 13 or app/rag/

Session 14 lives entirely in `app/agents/session14/`. Session 13 code is completely untouched. The agent reuses the `AgentLLMCaller` from Session 13 directly — no duplication.

---

## Session 14 — Getting Started (Students)

Everything you need to go from zero to running the reliable agent playground.

### Step 1 — Get the branch

**If you already have the repo cloned:**
```bash
git fetch origin
git checkout session14-agent-reliability
```

**If you are cloning for the first time:**
```bash
git clone https://github.com/SHREY247/genai-fastapi-backend.git
cd genai-fastapi-backend
git checkout session14-agent-reliability
```

---

### Step 2 — Set up your environment

```bash
# Create and activate virtual environment
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows

# Install dependencies (same requirements.txt as all prior sessions)
pip install -r requirements.txt
```

---

### Step 3 — Configure your API key

```bash
cp .env.example .env
# Open .env and fill in your Groq API key:
#   GROQ_API_KEY=gsk_...
```

> The agent uses `GROQ_MODEL` from `.env` (default: `llama-3.3-70b-versatile`).
> No other API key is needed for Session 14.

---

### Step 4 — Verify imports (no API key needed)

```bash
python -c "from app.agents.session14 import tools, parser, prompt, agent; print('Session 14 imports OK')"
```

**Expected:**
```
Session 14 imports OK
```

---

### Step 5 — Test the validation layer (no API key needed)

See how the Session 14 parser validates JSON outputs before tool dispatch:

```bash
python -c "
from app.agents.session14.parser import parse_and_validate
import json

# Valid action — passes all checks
good = '{\"type\": \"action\", \"thought\": \"check policy\", \"tool\": \"get_policy_info\", \"input\": {\"policy_type\": \"annual_leave\"}}'
print('=== Valid Action ===')
print(json.dumps(parse_and_validate(good), indent=2))

# Invalid tool name — caught before dispatch
bad_tool = '{\"type\": \"action\", \"thought\": \"check\", \"tool\": \"lookup_policy\", \"input\": {}}'
print()
print('=== Invalid Tool Name ===')
print(json.dumps(parse_and_validate(bad_tool), indent=2))

# Missing required argument — caught before dispatch
missing_arg = '{\"type\": \"action\", \"thought\": \"check\", \"tool\": \"check_leave_eligibility\", \"input\": {\"employee_id\": \"EMP-1001\"}}'
print()
print('=== Missing Required Arg ===')
print(json.dumps(parse_and_validate(missing_arg), indent=2))

# Valid final answer
final = '{\"type\": \"final\", \"thought\": \"done\", \"answer\": \"The annual leave cap is 18 days.\"}'
print()
print('=== Valid Final Answer ===')
print(json.dumps(parse_and_validate(final), indent=2))
"
```

**Expected:**
```
=== Valid Action ===
{"type": "action", "thought": "check policy", "tool": "get_policy_info", "input": {"policy_type": "annual_leave"}}

=== Invalid Tool Name ===
{"type": "error", "raw": "...", "reason": "Unknown tool: \"lookup_policy\". Valid tool names are: ..."}

=== Missing Required Arg ===
{"type": "error", "raw": "...", "reason": "Tool \"check_leave_eligibility\" is missing required argument(s): ['requested_days']. ..."}

=== Valid Final Answer ===
{"type": "final", "thought": "done", "answer": "The annual leave cap is 18 days."}
```

**Teaching point**: In Session 13, these errors would only surface when the tool function raised a `TypeError`. In Session 14, they're caught *before* the tool is called — deterministically, with clear error messages.

---

### Step 6 — Run the curated demo (3 examples)

```bash
python -m app.agents.session14.playground
```

This runs three pre-defined examples that build in complexity:

| Demo | Goal | Tools Used | Key Observation |
|------|------|-----------|-----------------|
| A — Simple lookup | "What is the annual leave policy?" | `get_policy_info` | JSON output, clean validation |
| B — Eligibility check | "Can EMP-1001 take 3 more?" | `check_leave_eligibility` | Schema validation before dispatch |
| C — Multi-step | Check eligibility + draft email | `check_leave_eligibility` → `draft_leave_email` | Multi-step with structured trace |

**What you will see per example:**
```
══════════════════════════════════════════════════════════════════════
  AGENT GOAL: What is the annual leave policy at Acme Corp?
══════════════════════════════════════════════════════════════════════

  ──────────────────────────────────────────────────
  │ Iteration 1 / 5
  ──────────────────────────────────────────────────

  [RAW LLM OUTPUT (attempt 1)]
    {"type": "action", "thought": "Look up annual leave policy",
     "tool": "get_policy_info", "input": {"policy_type": "annual_leave"}}

  [THOUGHT]
    Look up annual leave policy

  [ACTION]
    get_policy_info

  [INPUT]
    {"policy_type": "annual_leave"}

  [OBSERVATION]
    {"policy_type": "annual_leave", "annual_cap_days": 18, ...}

  ──────────────────────────────────────────────────
  │ Iteration 2 / 5
  ──────────────────────────────────────────────────

  [FINAL ANSWER]
    Acme Corp employees accrue 18 days of paid annual leave...

  [✓ SUCCESS]
    Iterations:         2
    Total LLM calls:    2
    Termination reason: final_answer
```

**Key difference from Session 13**: Notice the raw JSON output, the validation pass, and the `termination_reason` in the summary.

---

### Step 7 — Ask your own question (ad-hoc mode)

```bash
python -m app.agents.session14.playground --query "What is the sick leave policy?"

python -m app.agents.session14.playground --query "Can EMP-1002 take 10 more days of annual leave?"

python -m app.agents.session14.playground --query "Employee EMP-1001 has taken 15 annual leave days. Check eligibility for 3 more days and draft an email if eligible. The reason is a family vacation."
```

---

### Step 8 — Compare Session 13 vs 14 side by side

```bash
python -m app.agents.session14.playground --compare
```

This runs the **same query** on both the Session 13 `PolicyAgent` and the Session 14 `ReliablePolicyAgent`, printing both traces back-to-back.

**What to notice:**
- Session 13 uses `Thought: / Action: / Action Input:` (free text)
- Session 14 uses JSON objects with validation
- Session 14 reports *why* it stopped (`termination_reason`)
- Session 14 counts total LLM calls including any retries
- Both produce the same correct answer — but Session 14 is more predictable

---

### Step 9 — Run the agent programmatically

Useful for explaining single runs in the REPL:

```bash
python -c "
from app.agents.session14.agent import ReliablePolicyAgent

agent = ReliablePolicyAgent(max_iterations=5, max_format_retries=2)
result = agent.run('Can EMP-1001 take 3 more days of annual leave?')

print()
print('Iterations used:', result['iterations'])
print('Total LLM calls:', result['total_llm_calls'])
print('Success        :', result['success'])
print('Stopped because:', result['termination_reason'])
print('Final answer   :', result['answer'][:100], '...')
"
```

**Expected:**
```
Iterations used: 2
Total LLM calls: 2
Success        : True
Stopped because: final_answer
Final answer   : Yes, EMP-1001 can take 3 more days. They have used 15 of their 18-day cap... ...
```

---

## Session 14 — Common Issues

| Issue | Cause | Fix |
|-------|-------|-----|
| `GROQ_API_KEY is not set` | `.env` not configured | `cp .env.example .env` then add key |
| `Rate limit reached` (429) | Groq free-tier TPM limit | Wait ~60s between runs. The caller has a 5s auto-retry. |
| `ModuleNotFoundError: app` | Running from wrong directory | Always run from repo root: `cd genai-fastapi-backend` |
| Agent terminates with `format_failure` | LLM not returning JSON | Check `GROQ_MODEL` in `.env`. `llama-3.3-70b-versatile` is recommended. |
| `termination_reason: max_iterations` | Task too complex for budget | Increase `max_iterations` (default: 5) |

---

## Session 14 — Architecture Diagram

```
User Goal
    │
    ▼
 ┌──────────────────────────────────────────────────────┐
 │           ReliablePolicyAgent.run()                  │
 │                                                      │
 │  ┌──────────────────────────────────────────┐        │
 │  │  1. build_prompt()                       │        │
 │  │     goal + JSON scratchpad               │        │
 │  └───────────────┬──────────────────────────┘        │
 │                  │                                   │
 │  ┌───────────────▼──────────────────────────┐        │
 │  │  2. AgentLLMCaller.generate()            │        │
 │  │     Groq API (temperature=0)             │        │
 │  └───────────────┬──────────────────────────┘        │
 │                  │                                   │
 │  ┌───────────────▼──────────────────────────┐        │
 │  │  3. parse_and_validate()        ◄────┐   │        │
 │  │     JSON parse + schema check   │    │   │        │
 │  │     "action" / "final" / "error"│    │   │        │
 │  └───────────────┬─────────────────┘    │   │        │
 │                  │                      │   │        │
 │          ┌───────┴───────┐         ┌────┘   │        │
 │          ▼               ▼         │        │        │
 │      [action]        [error]     retry      │        │
 │      Validate        Build       (max 2)    │        │
 │      tool+input      correction             │        │
 │      Execute tool    prompt                  │        │
 │      Append obs.                             │        │
 │      Loop again                              │        │
 │          │                                   │        │
 │          ▼                                   │        │
 │      [final]                                 │        │
 │      Return answer ──────────────────────────┼──► Answer
 │                                              │
 └──────────────────────────────────────────────────────┘

 Max iterations: 5  |  Max format retries: 2  |  Tool error limit: 2
```

---

## Session 14 — Key Takeaways for Students

1. **Structured outputs > free text** — JSON parsing is deterministic; string matching is fragile.
2. **Validate before you execute** — Check tool names, required fields, and types *before* calling the function.
3. **Retry with bounds** — Correction prompts give the LLM a second chance, but capped at 2 to avoid infinite loops.
4. **Know why it stopped** — `termination_reason` tells you: `final_answer`, `format_failure`, `tool_failure`, `max_iterations`, or `llm_error`.
5. **Same loop, better edges** — The core ReAct loop is identical to Session 13. What changed is how the system handles the cases where things go wrong. That's reliability.

---

## Session 14 — In-Class Demo Commands

Run these in order during the live session. Each builds on the previous.

### Step 1 — Test the validation layer (no API key needed)

**Goal**: Show how Session 14 validates LLM outputs *before* tool dispatch.

```bash
python -c "
from app.agents.session14.parser import parse_and_validate
import json

# Valid action
print('=== Valid Action ===')
print(json.dumps(parse_and_validate('{\"type\": \"action\", \"thought\": \"check\", \"tool\": \"get_policy_info\", \"input\": {\"policy_type\": \"annual_leave\"}}'), indent=2))

# Invented tool — caught!
print()
print('=== Invented Tool ===')
print(json.dumps(parse_and_validate('{\"type\": \"action\", \"thought\": \"check\", \"tool\": \"search_policy\", \"input\": {}}'), indent=2))

# Missing argument — caught!
print()
print('=== Missing Argument ===')
print(json.dumps(parse_and_validate('{\"type\": \"action\", \"thought\": \"check\", \"tool\": \"check_leave_eligibility\", \"input\": {\"employee_id\": \"EMP-1001\"}}'), indent=2))
"
```

**Teaching point**: In Session 13, these would crash at runtime. In Session 14, they're caught before the tool is called.

---

### Step 2 — Compare Session 13 vs 14 on the same query

**Goal**: See both agents run back-to-back. Same answer, different reliability.

```bash
python -m app.agents.session14.playground --compare
```

**Teaching point**: Point to the `termination_reason` and `total_llm_calls` — Session 14 tells you *why* it stopped and how much work it did, including retries.

---

### Step 3 — Demo A: Simple policy lookup

**Goal**: One tool call with JSON output and validation.

```bash
python -m app.agents.session14.playground --query "What is the annual leave policy at Acme Corp?"
```

**Expected**: `FINAL ANSWER` in 2 iterations. Termination reason: `final_answer`.

---

### Step 4 — Demo B: Eligibility check

**Goal**: Schema-validated tool call with structured inputs.

```bash
python -m app.agents.session14.playground --query "Can EMP-1001 take 3 more days of annual leave?"
```

**Expected**: `eligible: true`. Schema validation confirms `employee_id` (str) and `requested_days` (int) before dispatch.

---

### Step 5 — Demo C: Multi-step chain (eligibility + email)

**Goal**: Two tools, conditional logic, full reliable agent loop.

```bash
python -m app.agents.session14.playground --query "Employee EMP-1002 has taken 5 days. Check if they can take 3 more days of annual leave. If eligible, draft a leave request email to their manager. The reason is a family vacation."
```

**Expected**: 3 iterations — `check_leave_eligibility` → `draft_leave_email` → `FINAL ANSWER`.

---

### Step 6 — Full curated demo

```bash
python -m app.agents.session14.playground
```

Runs all 3 demos with the printed upgrade comparison table at the end.

---

### Step 7 — Ad-hoc query (any question)

```bash
python -m app.agents.session14.playground --query "What is the paternity leave duration?"
python -m app.agents.session14.playground --query "Can EMP-1003 take 1 more day of annual leave?"
```

Replace the query with any live audience question.

---

## What's New in Session 15

Session 15 is the **architectural upgrade** from a single reliable agent to a **coordinated multi-agent system**.

### The Core Question

Session 14 proved that one agent can validate its own outputs and retry on failure.
But what if the *task itself* needs to be decomposed? What if step 2 depends on step 1's result?

> Session 15 teaches exactly that:
> **Task decomposition + typed agent handoffs = multi-agent architecture.**

### What Changes from Session 14

| Session 14 | Session 15 |
|---|---|
| One agent does planning + execution + validation | Four separate agents — each with ONE role |
| Free-form tool dispatch in a loop | Explicit `Plan` with ordered `PlanStep` objects |
| No dependency tracking between steps | `depends_on` field enforces ordering |
| Single `result` dict returned | Typed `FinalResponse` with `executed_steps` |
| LLM called every iteration | Zero LLM calls — full architecture visible |

### Architecture Overview

```
User Query
    │
    ▼
┌───────────┐    Plan     ┌────────────┐  ExecutionResult  ┌─────────────┐
│  Planner  │ ──────────▶ │  Executor  │ ─────────────────▶ │  Validator  │
└───────────┘             └────────────┘                    └─────────────┘
                                                                     │
                                                          ValidationResult
                                                                     │
                                                                     ▼
                                                           ┌──────────────────┐
                                                           │   Orchestrator   │
                                                           │  (coordinates    │
                                                           │   everything)    │
                                                           └──────────────────┘
                                                                     │
                                                                     ▼
                                                              FinalResponse
```

### New Modules

| File | Purpose |
|------|---------|
| `app/agents/session15/models.py` | Typed contracts: `PlanStep`, `Plan`, `ExecutionResult`, `ValidationResult`, `FinalResponse` |
| `app/agents/session15/planner.py` | `PlannerAgent` — rule-based query decomposition |
| `app/agents/session15/executor.py` | `ExecutorAgent` — single-step tool dispatch |
| `app/agents/session15/validator.py` | `ValidatorAgent` — per-tool deterministic validation |
| `app/agents/session15/orchestrator.py` | `Orchestrator` — coordinates all agents, manages dependencies |
| `app/agents/session15/playground.py` | CLI runner — 4 classroom demos + `--query` mode |

### No New Dependencies

Session 15 uses **zero new dependencies**. It reuses the 3 mock tools from `app/agents/session14/tools.py` without modification.

---

## Session 15 — Getting Started (Students)

### Step 1 — Get the branch

```bash
git fetch origin
git checkout session15-multi-agent-systems
```

### Step 2 — Set up your environment

```bash
python3 -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows
pip install -r requirements.txt
```

### Step 3 — Configure your API key

```bash
cp .env.example .env
# Add GROQ_API_KEY=gsk_...
```

> Session 15 makes **zero LLM calls** — no API key is needed for the demo.
> The key is only required if you want to extend the Planner with an LLM later.

### Step 4 — Verify imports (no API key needed)

```bash
python3 -c "from app.agents.session15 import models, planner, executor, validator, orchestrator; print('Session 15 imports OK')"
```

**Expected:**
```
Session 15 imports OK
```

---

## Session 15 — Demo Commands

### 1. Full Classroom Demo (4 curated scenarios)

```bash
python3 -m app.agents.session15.playground
# or identically:
python3 -m app.agents.session15.playground --demo
```

**What to watch for:**
- `[PLAN]` — the Planner's decomposition of the query into steps
- `[EXECUTE]` — which tool the Executor called and what it returned
- `[VALIDATE]` — the Validator's verdict on each result
- `[FINAL]` — the assembled FinalResponse

---

### 2. Policy Queries (single-step plan)

```bash
# Annual leave policy
python3 -m app.agents.session15.playground --query "What is the annual leave policy at Acme Corp?"

# Sick leave policy
python3 -m app.agents.session15.playground --query "What is the sick leave policy?"

# Maternity leave policy
python3 -m app.agents.session15.playground --query "What is the maternity leave policy?"

# Paternity leave policy
python3 -m app.agents.session15.playground --query "What is the paternity leave policy?"
```

**Expected pattern per query:**
```
[PLAN] 1 step → get_policy_info
[EXECUTE] success=True
[VALIDATE] approved=True — Policy info for '...' is valid...
[FINAL] success=True
```

---

### 3. Eligibility Checks (single-step plan)

```bash
# EMP-1001 — 15 days taken, eligible for 3 more (0 remaining at cap)
python3 -m app.agents.session15.playground --query "Can EMP-1001 take 3 days of annual leave?"

# EMP-1002 — 5 days taken, clearly eligible
python3 -m app.agents.session15.playground --query "Can EMP-1002 take 3 days of annual leave?"

# EMP-1004 — 0 days taken, clearly eligible
python3 -m app.agents.session15.playground --query "Can EMP-1004 take 5 days of annual leave?"
```

---

### 4. Multi-Step: Eligibility + Email (two-step plan with dependency)

```bash
# EMP-1002 — ELIGIBLE → email IS drafted ✅
python3 -m app.agents.session15.playground --query "Check whether EMP-1002 can take 3 days of annual leave and draft an email to the manager if eligible."

# EMP-1003 — NOT ELIGIBLE → clean stop, email skipped ✅
python3 -m app.agents.session15.playground --query "Check whether EMP-1003 can take 3 days of annual leave and draft an email to the manager if eligible."
```

**Expected for EMP-1003 (key teaching moment):**
```
[FINAL] success=True     ← system worked correctly; the answer is just "no"
POST-RUN SUMMARY
  ✓ step_1: check_leave_eligibility
  ✗ step_2: draft_leave_email        ← intentionally skipped
```

> **Teaching moment:** `success=True` even though the email was not drafted.
> The system executed correctly. The *answer* is "not eligible." That is
> different from the system *failing*.

---

### Quick Reference — Session 15 All Commands

```bash
# ── Full Demo (classroom) ──────────────────────────────────────────────────
python3 -m app.agents.session15.playground
python3 -m app.agents.session15.playground --demo

# ── Policy Queries ─────────────────────────────────────────────────────────
python3 -m app.agents.session15.playground --query "What is the annual leave policy at Acme Corp?"
python3 -m app.agents.session15.playground --query "What is the sick leave policy?"
python3 -m app.agents.session15.playground --query "What is the maternity leave policy?"
python3 -m app.agents.session15.playground --query "What is the paternity leave policy?"

# ── Eligibility Checks ─────────────────────────────────────────────────────
python3 -m app.agents.session15.playground --query "Can EMP-1001 take 3 days of annual leave?"
python3 -m app.agents.session15.playground --query "Can EMP-1002 take 3 days of annual leave?"
python3 -m app.agents.session15.playground --query "Can EMP-1004 take 5 days of annual leave?"

# ── Multi-Step: Eligibility + Email ────────────────────────────────────────
python3 -m app.agents.session15.playground --query "Check whether EMP-1002 can take 3 days of annual leave and draft an email to the manager if eligible."
python3 -m app.agents.session15.playground --query "Check whether EMP-1003 can take 3 days of annual leave and draft an email to the manager if eligible."
```

---

## Session 15 — Employee Reference Data

| ID | Name | Manager | Leave Taken | Cap | Remaining |
|----|------|---------|-------------|-----|-----------|
| EMP-1001 | Alice Sharma | Sarah Chen | 15 days | 18 | 3 days |
| EMP-1002 | Bob Meyers | Sarah Chen | 5 days | 18 | 13 days |
| EMP-1003 | Priya Nair | James Wright | 18 days | 18 | **0 days (at cap)** |
| EMP-1004 | Carlos Mendez | James Wright | 0 days | 18 | 18 days |

---

## Session 15 — Key Takeaways for Students

1. **Role separation** — each agent has ONE bounded responsibility: Planner plans, Executor executes, Validator validates, Orchestrator coordinates.
2. **Typed contracts** — agents exchange `Plan`, `ExecutionResult`, `ValidationResult` — not raw strings or dicts. Strong typing at every boundary.
3. **Dependencies are explicit** — `depends_on` in `PlanStep` means the Orchestrator can skip downstream steps cleanly when an upstream step fails.
4. **Zero LLM calls** — the entire architecture runs deterministically. A comment in `planner.py` shows exactly where to plug an LLM planner in.
5. **Extensibility** — adding a new agent (e.g., `SummarizationAgent`) requires one new file and one new line in the Orchestrator.

---

## What's New in Session 16

Session 16 adds the **Control Layer (Part 1)** on top of Session 15.
Two new layers are added: **Trace** and **Evaluation**.

### The Core Question

Session 15 proved the multi-agent pipeline works. But how do we *know* each step
produced a good output? How do we *see* exactly what flowed in and out?

> Session 16 teaches exactly that:
> **Before you can control a system, you must be able to observe it.**

### What Changes from Session 15

| Session 15 | Session 16 (adds) |
|---|---|
| Planner / Executor / Validator / Orchestrator | Everything from S15 — unchanged |
| `FinalResponse` returned at end | `(FinalResponse, ExecutionTrace)` tuple returned |
| No per-step visibility after the run | `ExecutionTrace` — full record of every step |
| No scoring of individual steps | `Evaluator` — deterministic score + feedback per step |
| Inline `[EXECUTE]` / `[VALIDATE]` logs | + `[TRACE]` and `[EVAL]` tags printed during execution |
| Post-run summary table | + `★ STEP TRACE SUMMARY` and `★ EVALUATION SUMMARY` tables |

### Session 15 Code Untouched

Session 16 lives entirely in `app/agents/session16/`.
All Session 15 files remain byte-for-byte identical.
`session16/models.py` re-imports Session 15 models via `from app.agents.session15.models import ...`.

### New Modules

| File | Purpose |
|------|---------|
| `app/agents/session16/models.py` | Re-exports S15 models + adds `StepTrace`, `ExecutionTrace` |
| `app/agents/session16/evaluation.py` | `StepEvaluation` + `Evaluator` (3 deterministic scoring rules) |
| `app/agents/session16/orchestrator.py` | Wraps each executor call with trace capture; calls `Evaluator`; returns `(FinalResponse, ExecutionTrace)` |
| `app/agents/session16/playground.py` | Unpacks the tuple; prints `★ STEP TRACE SUMMARY` and `★ EVALUATION SUMMARY` |

### Evaluator Scoring Rules

| Condition | `is_successful` | `score` | Feedback |
|-----------|-----------------|---------|----------|
| `output_data` is `None` | `False` | `0.0` | "No output produced" |
| `output_data` is `{}` (empty dict) | `False` | `0.2` | "Empty output" |
| `output_data` has data | `True` | `1.0` | "Output present and non-empty" |

### Console output tags (what's new ★)

```
[PLAN]     → what the Planner decomposed the query into          (unchanged)
[EXECUTE]  → which tool the Executor called and what it returned (unchanged)
[TRACE] ★  → input, output, and status captured for the step     (NEW)
[EVAL]  ★  → deterministic score + feedback for the step         (NEW)
[VALIDATE] → what the Validator approved or rejected             (unchanged)
[FINAL]    → the assembled result                                (unchanged)

After each run:
★ STEP TRACE SUMMARY   → clean table of all step inputs/outputs/statuses
★ EVALUATION SUMMARY   → score and feedback for every step
```

---

## Session 16 — Getting Started (Students)

### Step 1 — Get the branch

```bash
git fetch origin
git checkout session-16
```

### Step 2 — Set up your environment

```bash
python3 -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows
pip install -r requirements.txt
```

### Step 3 — Configure your API key

```bash
cp .env.example .env
# Add GROQ_API_KEY=gsk_...
```

> Session 16 makes **zero LLM calls** — no API key is needed to run the full demo.

### Step 4 — Verify imports (no API key needed)

```bash
python3 -c "
from app.agents.session16.models import StepTrace, ExecutionTrace
from app.agents.session16.evaluation import Evaluator
from app.agents.session16.orchestrator import Orchestrator
print('Session 16 imports OK')
"
```

**Expected:**
```
Session 16 imports OK
```

### Step 5 — Smoke-test the Evaluator rules (no API key needed)

```bash
python3 -c "
from app.agents.session16.evaluation import Evaluator
from app.agents.session16.models import StepTrace

ev = Evaluator()

t1 = StepTrace(step_id='step_1', input_data={'x': 1}, output_data=None, status='failed', error='boom')
print('Rule 1 (None output)  score:', ev.evaluate_step(t1).score)   # 0.0

t2 = StepTrace(step_id='step_2', input_data={'x': 1}, output_data={}, status='success')
print('Rule 2 (empty output) score:', ev.evaluate_step(t2).score)   # 0.2

t3 = StepTrace(step_id='step_3', input_data={'x': 1}, output_data={'result': 'ok'}, status='success')
print('Rule 3 (data output)  score:', ev.evaluate_step(t3).score)   # 1.0
"
```

**Expected:**
```
Rule 1 (None output)  score: 0.0
Rule 2 (empty output) score: 0.2
Rule 3 (data output)  score: 1.0
```

---

## Session 16 — Demo Commands

### 1. Full Classroom Demo (4 curated scenarios)

```bash
python3 -m app.agents.session16.playground
# or identically:
python3 -m app.agents.session16.playground --demo
```

**What to watch for:**
- `[TRACE] ★` — input captured + output captured per step (inline, as they happen)
- `[EVAL] ★` — score and feedback per step (inline)
- `★ STEP TRACE SUMMARY` — clean post-run table of all steps
- `★ EVALUATION SUMMARY` — score table at a glance

---

### 2. Policy Queries (single-step — trace + eval visible)

```bash
# Annual leave policy
python3 -m app.agents.session16.playground --query "What is the annual leave policy at Acme Corp?"

# Sick leave policy
python3 -m app.agents.session16.playground --query "What is the sick leave policy?"

# Maternity leave policy
python3 -m app.agents.session16.playground --query "What is the maternity leave policy?"

# Paternity leave policy
python3 -m app.agents.session16.playground --query "What is the paternity leave policy?"
```

**Expected evaluation output per query:**
```
★ EVALUATION SUMMARY
─────────────────────────────────────────────────────────────────────
  Step ID              Success    Score    Feedback
  ──────────────────── ───────── ─────── ──────────────────────────────
  step_1               ✓ True    1.0     Output present and non-empty...
```

---

### 3. Eligibility Checks (single-step — score should be 1.0)

```bash
# EMP-1001 — eligible
python3 -m app.agents.session16.playground --query "Can EMP-1001 take 3 days of annual leave?"

# EMP-1002 — eligible
python3 -m app.agents.session16.playground --query "Can EMP-1002 take 3 days of annual leave?"

# EMP-1004 — eligible
python3 -m app.agents.session16.playground --query "Can EMP-1004 take 5 days of annual leave?"
```

---

### 4. Multi-Step: Eligibility + Email (two steps traced + evaluated independently)

```bash
# EMP-1002 — ELIGIBLE → both steps traced, both scored 1.0 ✅
python3 -m app.agents.session16.playground --query "Check whether EMP-1002 can take 3 days of annual leave and draft an email to the manager if eligible."

# EMP-1003 — NOT ELIGIBLE → step_1 scored 1.0, step_2 traced as None (score 0.0) ✅
python3 -m app.agents.session16.playground --query "Check whether EMP-1003 can take 3 days of annual leave and draft an email to the manager if eligible."
```

**Expected STEP TRACE SUMMARY for EMP-1003:**
```
★ STEP TRACE SUMMARY
──────────────────────────────────────────────────────────────────────
  Step 1: step_1
    Input  : {'employee_id': 'EMP-1003', 'requested_days': 3}
    Output : {'eligible': False, 'employee_name': 'Priya Nair', ...}
   ## Session Progression Summary

```
Session 13 → Minimal ReAct loop (single agent, free-text parsing)
Session 14 → Reliable agent (structured JSON, validation, retry, observability)
Session 15 → Multi-agent system (Planner + Executor + Validator + Orchestrator)
Session 16 → Control Layer Part 1 (Trace + Evaluation — observe before controlling)
Session 17 → Control Layer Part 2 (Execution Memory + Adaptive Control: retry / skip / stop)
Session 18 → Plan-Level Intelligence (Plan Validity + Failure Propagation + Replanning)
```

| | Session 13 | Session 14 | Session 15 | Session 16 | Session 17 | Session 18 |
|---|---|---|---|---|---|---|
| **Agents** | 1 | 1 (upgraded) | 4 (coordinated) | 4 + Evaluator | 4 + Evaluator + Memory | 4 + PlanEvaluator + ReplanEngine |
| **Trace** | None | None | None | Per-step `StepTrace` | Per-step `StepTrace` | Per-step + plan-level trace |
| **Evaluation** | None | None | None | Deterministic score | Deterministic score | Step score + Plan validity |
| **Control actions** | Retry (basic) | Retry (bounded) | None | None (observe only) | retry / skip / stop | + local_replan / branch_replan / full_replan |
| **Memory** | None | None | None | None | Per-step retries & evals | + replan count, history, plan hashes |
| **Loop safety** | None | None | None | None | None | Plan hash loop guard |
| **Return shape** | `result` dict | `result` dict | `FinalResponse` | `(FinalResponse, ExecutionTrace)` | `(FinalResponse, ExecutionTrace)` | `RunResult` (full trace + memory) |
| **LLM calls** | Every step | Every step | Zero | Zero | Zero | Zero |

---

## What's New in Session 17

Session 17 completes the Control Layer by adding the **Execution Memory** and **Adaptive System Control Loop**.

### The Core Problem

Session 16 gave us observability — we can see if a step failed and accurately score the failure deterministically. However, we did nothing about it. If the tool returned an empty payload, the Orchestrator threw its hands up. 

> Session 17 completes the closed loop:
> **Plan → Execute → Trace → Evaluate → Control → Continue**

### What Changes from Session 16

| Session 16 | Session 17 |
|---|---|
| Evaluate failures but take no automated action. | Map evaluations and memory history to actionable decisions (`retry | skip | stop | continue`). |
| System gives up or halts linearly upon failures. | Deterministic control dynamically recovers through retry thresholds and skipping. |
| Trace logs are recorded but not used to shape flow. | Orchestrator maintains an internal `ExecutionMemory` context spanning retries. |

### New Modules

| File | Purpose |
|------|---------| 
| `app/agents/session17/memory.py` | `ExecutionMemory` — contextual step tracking for failure metrics and attempt logs |
| `app/agents/session17/control.py` | Evaluates into a `ControlDecision` object |
| `app/agents/session17/policy.py` | `control_policy()` — maps step evaluations & retry records into a rigid deterministic logic gate |
| `app/agents/session17/orchestrator.py` | Now drives the workflow using an inner \`while\` loop powered by control conditions |
| `app/agents/session17/playground.py` | Monkey-patches broken mock behaviors to forcefully trigger Soft Failures (Retries), Max Retries (Skips), and Crashes (Stops) |

---

## Session 17 — Demo Commands

Run these to explore the three core adaptive execution scenarios. No API keys are required for this pure Python agent loop.

### 1. Full Adaptive Classroom Demonstrations

```bash
python3 -m app.agents.session17.playground --demo
```
This single command runs all three targeted demos back to back:
1. **DEMO 1 (Retry on Soft Failure)**: Simulates a recoverable flaky tool that fails on try 1, correctly issues a `RETRY`, and succeeds on try 2 without breaking the pipeline.
2. **DEMO 2 (Skip on Max Retries)**: Simulates a tool continuously failing over the arbitrary `max_retries` threshold, forcing the agent sequence to strategically `SKIP` execution.
3. **DEMO 3 (Stop on Critical Crashes)**: Simulates a hard critical malfunction within a tool logic yielding immediate disruption, a score of `0.0`, and total `STOP` shutdown.

### 2. Ad-hoc Exploration
You can run a normal path similar to past sessions using standard arguments.
```bash
python3 -m app.agents.session17.playground --query "What is the annual leave policy?"
```

---

## Session Progression Summary

```
Session 13 → Minimal ReAct loop (single agent, free-text parsing)
Session 14 → Reliable agent (structured JSON, validation, retry, observability)
Session 15 → Multi-agent system (Planner + Executor + Validator + Orchestrator)
Session 16 → Control Layer Part 1 (Trace + Evaluation — observe before controlling)
Session 17 → Control Layer Part 2 (Execution Memory + Adaptive Control: retry / skip / stop)
Session 18 → Plan-Level Intelligence (Plan Validity + Failure Propagation + Replanning)
```

| | Session 17 | Session 18 |
|---|---|---|
| **Control levels** | 1 (step) | 3 (system / plan / step) |
| **After failure** | retry / skip / stop | + local_replan / branch_replan / full_replan |
| **Memory** | Per-step retries & evals | + replan count, history, plan hashes |
| **Loop safety** | None | Plan hash loop guard |
| **Evaluation** | Step score only | Step score + Plan validity |
| **LLM calls** | Zero | Zero |

---

## What's New in Session 18

Session 18 upgrades the agent from **step-level intelligence** to **plan-level intelligence**.

> **A failed step does not equal an invalid plan. A successful step does not equal a valid plan.**

Session 17 can retry/skip/stop on individual step outcomes — but it has no concept of plan-wide validity. A step can succeed yet leave the plan broken (e.g., a scraper returns HTML with no pricing data). Conversely, a step can fail without invalidating the goal (e.g., a transient timeout — just retry it, don't replan).

### New Execution Loop

```
Session 17: Plan → Execute → Trace → Evaluate → Control → Continue
Session 18: Plan → Execute → Trace → Evaluate Step → Update Memory
                → Evaluate Plan → Decide (3-level) → Replan if needed → Continue
```

### What Changes from Session 17

| Session 17 | Session 18 |
|---|---|
| 1 control level (step only) | 3 control levels: system → plan → step |
| retry / skip / stop | Also: `local_replan` / `branch_replan` / `full_replan` |
| No plan validity check | `PlanEvaluator` runs after every step |
| No replanning | `ReplanEngine` with 3 types + fallback catalogue |
| No loop prevention | MD5 plan hash loop guard |

### Session 17 Code Untouched

Session 18 is a completely new package under `app/agents/session18/`. Nothing in session17/ changes.

### New Modules

| File | Purpose |
|------|---------|
| `app/agents/session18/models.py` | `PlanEvaluation`, `PlanState`, `PlanRevision`, `ReplanDecision` |
| `app/agents/session18/planner.py` | 4 scenario plan templates (no LLM) |
| `app/agents/session18/executor.py` | Injectable `TOOL_REGISTRY` for scenario isolation |
| `app/agents/session18/evaluator.py` | Extended step evaluator — new `score=0.5` strategy failure band |
| `app/agents/session18/memory.py` | Extended `ExecutionMemory` — replan tracking + loop detection |
| `app/agents/session18/plan_evaluator.py` | `PlanEvaluator` — 4 deterministic rules |
| `app/agents/session18/control.py` | 3-level control hierarchy |
| `app/agents/session18/replan_engine.py` | `ReplanEngine` — local / branch / full replan |
| `app/agents/session18/orchestrator.py` | 8-step execution loop |
| `app/agents/session18/scenarios.py` | 4 deterministic teaching scenarios with mock tools |
| `app/agents/session18/playground.py` | CLI runner with `--scenario` flag |
| `app/agents/session18/README.md` | Detailed architecture notes |

---

## Session 18 — Getting Started (Students)

### Prerequisites

- Python 3.10+
- **No API keys needed** — fully deterministic, zero LLM calls
- No new pip packages required

### Step 1 — Switch to the Session 18 branch

```bash
git fetch
git checkout session-18-plan-validity-replanning
```

### Step 2 — Sanity check

```bash
python3 -m app.agents.session18.playground --scenario transient_timeout
```

If you see `[EXECUTE]`, `[STEP EVAL]`, `[PLAN EVAL]`, and `[CONTROL]` blocks in the output, you are ready to go.

---

## Session 18 — Demo Commands

No API keys required. All scenarios are fully deterministic — identical output on every run.

### Run All Four Scenarios (Recommended First Run)

```bash
python3 -m app.agents.session18.playground
```

Runs all four teaching scenarios back-to-back. Best for a classroom overview.

---

### Individual Scenario Demos

#### Scenario 1 — Missing Prerequisite (Full Replan)

```bash
python3 -m app.agents.session18.playground --scenario customer_missing
```

**What happens:** Customer `CUST-404` not in CRM → `score=0.0` → PlanEvaluator Rule 1 fires (critical failure + downstream deps blocked) → `full_replan` triggered → system tries an archive data source.

**Key teaching moment:** "The plan evaluator detected a critical failure AND saw that two downstream steps depended on its output. That is why it requested a full replan — not just a retry."

**Look for in output:**
```
[STEP EVAL]  score=0.0  | Domain error: Customer 'CUST-404' not found
[PLAN EVAL] ✗ INVALID   | Rule 1: critical failure, downstream steps blocked
[CONTROL]   action=FULL_REPLAN
[REPLAN]    Triggering full_replan at 'step_1'
```

---

#### Scenario 2 — Transient Failure (Retry, Not Replan)

```bash
python3 -m app.agents.session18.playground --scenario transient_timeout
```

**What happens:** PDF loader times out on first call (returns `{}`), `score=0.2` → PlanEvaluator Rule 4: looks transient, no replan needed → step-level retry → succeeds on second attempt.

**Key teaching moment:** "The plan was evaluated as VALID even though the step failed. That is the distinction — step failure does not equal plan failure."

**Look for:**
```
[STEP EVAL]  score=0.2  | Empty output — soft failure (retry eligible)
[PLAN EVAL] ✓ VALID     | Rule 4: looks transient. Step retry may recover it.
[CONTROL]   action=RETRY
[STEP EVAL]  score=1.0  | Output present. Step succeeded.   <- on retry
Status: SUCCESS | Replan count: 0
```

---

#### Scenario 3 — Strategy Failure (Branch Replan)

```bash
python3 -m app.agents.session18.playground --scenario strategy_failure
```

**What happens:** Web scraper runs and returns `{"complete": False, "prices": []}` → `score=0.5` (new band: tool ran but output is strategically useless) → PlanEvaluator Rule 3 fires → `branch_replan` replaces scraping steps with API-based steps → SUCCESS.

**Key teaching moment:** "score=0.5 is new in Session 18. It means the tool ran fine but the output is strategically unusable. That is a different signal from a crash (0.0) or a timeout empty (0.2)."

**Look for:**
```
[STEP EVAL]  score=0.5  | Incomplete output — strategy signal (complete=False)
[PLAN EVAL] ✗ INVALID   | Rule 3: strategy failure — branch replan required
[CONTROL]   action=BRANCH_REPLAN
[REPLAN]    Triggering branch_replan at 'step_2'
Status: SUCCESS | Replan count: 1
```

---

#### Scenario 4 — Infinite Replan Trap (Loop Guard)

```bash
python3 -m app.agents.session18.playground --scenario replan_loop
```

**What happens:** Calendar service permanently down → `full_replan` → backup calendar also down → second `full_replan` → same plan hash produced again → **loop guard fires** → clean stop.

**Key teaching moment:** "Without plan hash comparison, the system would loop forever: replan → same plan → fail → replan → same plan → ..."

**Look for:**
```
[CONTROL]   action=FULL_REPLAN          <- attempt 1
[REPLAN]    Triggering full_replan
[CONTROL]   action=FULL_REPLAN          <- attempt 2
[REPLAN]    Triggering full_replan
[LOOP GUARD] New plan identical to previous — stopping to prevent infinite loop
Status: FAILED | Replan count: 2
```

---

### Quick Reference — Session 18 All Commands

```bash
# Switch to the correct branch
git checkout session-18-plan-validity-replanning

# Sanity check (no replan triggered — good for verifying setup)
python3 -m app.agents.session18.playground --scenario transient_timeout

# All 4 scenarios at once
python3 -m app.agents.session18.playground

# Individual scenarios
python3 -m app.agents.session18.playground --scenario customer_missing
python3 -m app.agents.session18.playground --scenario transient_timeout
python3 -m app.agents.session18.playground --scenario strategy_failure
python3 -m app.agents.session18.playground --scenario replan_loop
```

---

## Session 18 — Key Takeaways for Students

1. **Step success does not equal plan validity** — a tool can return data that breaks the plan's strategy.
2. **Three control levels** — system stop overrides plan replan which overrides step retry/skip.
3. **Replan scope matters** — transient timeout = retry. Broken strategy = branch replan. Catastrophic failure = full replan.
4. **score=0.5 is a new signal** — "tool ran, output is strategically unusable." Distinct from crash (0.0) or transient empty (0.2).
5. **Loop guards are essential** — without plan hash comparison, a broken environment triggers infinite replanning.
6. **Everything is deterministic** — every decision traces to an explicit rule. No black-box LLM behaviour in the control layer.

---

## Session 18 — Common Issues

| Issue | Fix |
|-------|-----|
| `ModuleNotFoundError: No module named 'app.agents.session18'` | Run `git checkout session-18-plan-validity-replanning` from the repo root |
| `Error: unknown scenario 'X'` | Valid values: `customer_missing`, `transient_timeout`, `strategy_failure`, `replan_loop` |
| `Command 'python' not found` | Use `python3 -m app.agents.session18.playground ...` |
| Output looks different from expected | Session 18 is deterministic — check for local changes with `git status` |
| No `[REPLAN]` lines appearing | Only `customer_missing`, `strategy_failure`, and `replan_loop` trigger replans. `transient_timeout` only retries. |

---

## Session 19 — Decision Layer & Constraint Filtering

Session 19 introduces a **Decision Layer** that occurs *before* traditional execution. It dynamically generates multiple strategies, filters them against defined constraints, and scores surviving candidates to determine the best path forward.

**Pipeline Update:**
`generate → filter (constraints) → evaluate → select → execute`

### Usage

**Run the default demo (LLM evaluation query):**
```bash
python3 -m app.agents.session19.playground
```

**Run a custom query:**
```bash
python3 -m app.agents.session19.playground --query "Generate customer retention email"
```

### What to Look For in the Output

1. **GENERATED STRATEGIES**: See 2-3 candidate strategies dynamically generated for the goal with varying risk, latency, and cost variants.
2. **CONSTRAINT FILTERING**: Notice strategies being forcefully rejected if they violate constraints (e.g., cost > 5.0, latency > 6.0, or unacceptable risk).
3. **STRATEGY SCORES**: Evaluator computes scores purely by `(1/cost) + (1/latency) + risk_bonus` — keeping math fully transparent for classroom explanations.
4. **SESSION 18 DELEGATION**: Note the architecture — Session 19 implements the Open/Closed Principle. It wraps the Session 18 orchestrator. The winning strategy gets transformed into a `Plan`, and Session 18 assumes execution responsibilities (with its original step evaluations, control loops, and retry fallbacks still fully active).

### Quick Reference — Session 19 All Commands

```bash
# Switch to the correct branch
git checkout session19-decision-layer

# Run the default demo (LLM evaluation + customer retention)
python3 -m app.agents.session19.playground

# Run a custom query
python3 -m app.agents.session19.playground --query "Summarize a policy document"
python3 -m app.agents.session19.playground --query "Generate customer retention email"
```

---

## Session 19 — Key Takeaways for Students

1. **Decision before execution** — choosing the right strategy is as important as executing it.
2. **Constraint filtering** — reject invalid strategies BEFORE scoring them (efficiency + correctness).
3. **Transparent scoring** — `(1/cost) + (1/latency) + risk_bonus` is simple enough to verify on paper.
4. **The `DecisionTrace`** is the "receipt" — it answers "why this strategy?" without re-running anything.
5. **Open/Closed Principle** — Session 19 wraps Session 18 via composition, never modifying it.
6. **Everything is deterministic** — no LLM calls, same output every time.

---

## Session 20 — Evaluation & Trace Debugging

Session 20 adds a **post-execution analysis layer** that evaluates whether the decision was actually good and diagnoses what went wrong when it wasn't.

**Pipeline Update:**
```
Session 19: decide → execute
Session 20: decide → execute → EVALUATE → DEBUG
```

### The Core Question

Session 19 taught: *"How does the system decide?"*
Session 20 teaches: *"Was that decision correct? Where did it fail? How do we know?"*

### What Changes from Session 19

| Session 19 | Session 20 (adds) |
|---|---|
| Decision + Execution pipeline | + Post-execution evaluation |
| DecisionTrace shows what was chosen | + EvaluationResult scores HOW GOOD the choice was |
| No post-run analysis | + TraceDebugger diagnoses failures with root cause + fix |
| Trace = logging | Trace = DEBUGGING EVIDENCE |

### New Modules

| File | Purpose |
|------|---------|
| `app/agents/session20/models.py` | `EvaluationResult` (3-score breakdown), `TraceDebugReport` (root-cause analysis) |
| `app/agents/session20/evaluation_engine.py` | `EvaluationEngine` — scores decision quality (40%), constraint adherence (30%), execution success (30%) |
| `app/agents/session20/trace_debugger.py` | `TraceDebugger` — detects 4 failure patterns with root-cause analysis |
| `app/agents/session20/playground.py` | Two-demo CLI: normal case + simulated selector bug |

### Evaluation Dimensions

| Dimension | Weight | What It Measures |
|------|-------|---------|
| Decision Quality | 40% | Was the best-scoring strategy actually selected? |
| Constraint Adherence | 30% | Did the selected strategy respect all constraints? |
| Execution Success | 30% | Did all execution steps complete successfully? |

### TraceDebugger Failure Patterns

| Pattern | Severity | Root Cause |
|---------|----------|------------|
| Constraint violation | Critical | Filter bug — violating strategy got through |
| Wrong strategy selected | High | Selector logic error or score mutation |
| All strategies weak | Medium | No strong options — generator or constraints issue |
| Execution failures | Variable | Tool reliability, not decision quality |
| No issue | — | System operating correctly |

---

## Session 20 — Getting Started (Students)

### Prerequisites

- Python 3.10+
- **No API keys needed** — fully deterministic, zero LLM calls
- No new pip packages required

### Step 1 — Switch to the Session 20 branch

```bash
git fetch origin
git checkout session20-evaluation-trace-debugging
```

### Step 2 — Verify imports (no API key needed)

```bash
python3 -c "
from app.agents.session20.models import EvaluationResult, TraceDebugReport
from app.agents.session20.evaluation_engine import EvaluationEngine
from app.agents.session20.trace_debugger import TraceDebugger
print('Session 20 imports OK')
"
```

**Expected:**
```
Session 20 imports OK
```

### Step 3 — Run the full demo

```bash
python3 -m app.agents.session20.playground
```

---

## Session 20 — Demo Commands

### Run Both Demos (Recommended First Run)

```bash
python3 -m app.agents.session20.playground
```

Runs both demo scenarios back-to-back. Best for classroom overview.

---

### Demo 1 — Normal Case (Good Decision)

**What happens:** DecisionEngine selects "Benchmark Suite" (highest score), all 4 execution steps succeed, evaluation confirms all three dimensions at 1.0.

**Look for in output:**
```
Decision Quality:     1.000  ████████████████████
Constraint Adherence: 1.000  ████████████████████
Execution Success:    1.000  ████████████████████
Overall Score:        1.000  ████████████████████

Detected Issues:
  🔍 No issues detected.

Root Cause:
  🎯 No failure detected — the decision and execution performed well.
```

**Teaching point:** *"When everything works, the evaluation is boring — and that's exactly what you want. A clean trace debug report means the system is operating correctly."*

---

### Demo 2 — Debug Case (Simulated Selector Bug)

**What happens:** The demo tampers with the DecisionTrace to simulate a selector bug — it swaps the selected strategy to the lowest-scoring option. The EvaluationEngine catches the suboptimal selection and the TraceDebugger diagnoses the root cause.

**Look for in output:**
```
⚠ SIMULATED BUG: selected_strategy was changed to a lower-scoring option.

Decision Quality:     0.655  █████████████░░░░░░░
Constraint Adherence: 1.000  ████████████████████
Execution Success:    1.000  ████████████████████
Overall Score:        0.862  █████████████████░░░

Failure Points:
  ⚠ Selected 'LLM-as-Judge' (score=1.583) is not the best. 'Benchmark Suite' scored 2.417.

Root Cause:
  🎯 Strategy selector chose 'LLM-as-Judge' but 'Benchmark Suite' had a higher score.

Recommended Fix:
  🔧 Review StrategySelector.select() logic.
```

**Teaching point:** *"This is why traces exist. Without the trace, you'd see 'it worked' and move on. With the trace, the evaluator catches that a suboptimal strategy was chosen — even though execution succeeded. That's the difference between LOGGING and DEBUGGING."*

---

### Quick Reference — Session 20 All Commands

```bash
# Switch to the correct branch
git checkout session20-evaluation-trace-debugging

# Verify imports
python3 -c "from app.agents.session20.evaluation_engine import EvaluationEngine; print('OK')"

# Run both demos
python3 -m app.agents.session20.playground
```

---

## Session 20 — Key Takeaways for Students

1. **Trace is not just logging** — it's debugging evidence. The EvaluationEngine reads traces like a doctor reads lab results.
2. **Three-score breakdown reveals WHERE things went wrong** — "Overall = 0.4" is useless. "Decision = 0.9, Execution = 0.0" tells you the problem is in the executor.
3. **The TraceDebugger detects patterns** — wrong selection, weak strategies, constraint violations, and execution failures are distinct failure modes.
4. **Root-cause analysis is actionable** — every debug report includes a specific fix recommendation.
5. **Post-execution evaluation catches subtle bugs** — a system can "succeed" (all steps pass) while making a suboptimal decision. Only evaluation-on-trace reveals this.
6. **Everything is deterministic** — every score traces to an explicit formula. No black-box behaviour.

---

## Session 20 — Common Issues

| Issue | Fix |
|-------|-----|
| `ModuleNotFoundError: No module named 'app.agents.session20'` | Run `git checkout session20-evaluation-trace-debugging` from the repo root |
| `ModuleNotFoundError: No module named 'app.agents.session19'` | Session 20 depends on Session 19 — both must exist on the branch |
| `Command 'python' not found` | Use `python3 -m app.agents.session20.playground ...` |

---

## Session 21 — Stateful Agent Workflows: Memory, Human-in-the-Loop, and Production Control

Session 21 shifts from the **multi-agent planner-executor architecture** to **production-grade stateful workflows**. Instead of coordinating multiple agents, we build a single cohesive workflow with explicit state management, memory layers, human-in-the-loop gates, and risk-based autonomy.

**Use Case:** Customer Support Resolution Workflow

### The Core Question

Sessions 13–20 taught: *"How do agents plan, execute, evaluate, and recover?"*
Session 21 teaches: *"How do you manage evolving state, enforce policies, involve humans at the right moments, and measure workflow quality?"*

### What's Different from Previous Sessions

| Previous Sessions (13–20) | Session 21 |
|---|---|
| Multi-agent coordination (Planner + Executor + Validator) | Single stateful workflow pipeline |
| Focus on planning, execution, evaluation | Focus on state, memory, human gates, risk |
| Trace = observability for debugging | Trace = append-only audit trail built into state |
| No concept of memory across runs | Short-term (session) + long-term (customer history) memory |
| No human involvement | Human-in-the-loop approval gate for high-risk actions |
| Agent decides and executes | Agent recommends; system decides autonomy level |

### Key Concepts

| Concept | What It Means |
|---------|---------------|
| **State** | The current, mutable snapshot of a workflow case (`SupportCase`) |
| **Trace** | An append-only log of every step the workflow took (`list[TraceEvent]`) |
| **Short-term Memory** | Session-scoped cache — discarded when the workflow ends |
| **Long-term Memory** | Persistent customer knowledge that outlives single workflows |
| **Human-in-the-Loop** | A synchronous gate that pauses the workflow for human review |
| **Risk-Based Autonomy** | Low risk → auto-resolve; high risk → require human approval |
| **Policy-Grounded Actions** | Decisions cite retrieved policy, never invented rules |

### Workflow Pipeline

```
Customer message
  → classify issue
  → determine priority
  → attach policy (mock RAG)
  → enrich with business data (order + customer lookup)
  → decide resolution (policy-grounded)
  → apply risk guard (low / medium / high)
  → human approval gate (if needed)
  → draft response
  → create ticket / log
  → compute workflow metrics
```

### New Modules

| File | Purpose |
|------|---------|
| `app/agents/session21/models.py` | `SupportCase`, `TraceEvent`, `OrderDetails`, `CustomerProfile`, `PolicyContext`, `WorkflowMetrics`, `WorkflowResult` |
| `app/agents/session21/memory.py` | `ShortTermMemory` (session cache) + `LongTermMemory` (persistent customer knowledge) |
| `app/agents/session21/policy_store.py` | 5 realistic policies + `retrieve_policy()` with priority-based escalation |
| `app/agents/session21/tools.py` | 4 deterministic mock tools + 3 fake orders + 3 fake customers |
| `app/agents/session21/workflow.py` | 9-step pipeline engine — the heart of the session |
| `app/agents/session21/metrics.py` | 4 workflow metrics: tool accuracy, completion, human intervention, step efficiency |
| `app/agents/session21/demo.py` | Runnable demo with 5 scenarios + memory demonstration |
| `app/agents/session21/README.md` | Detailed session docs with LangGraph bridge |

### Workflow Metrics

| Metric | Formula | What It Tells You |
|--------|---------|-------------------|
| Tool Selection Accuracy | Jaccard(expected, used) | Did the agent use the right tools? |
| Task Completion | 1.0 if terminal state | Did the workflow finish? |
| Human Intervention | 1.0 if approval needed | How often do humans step in? |
| Step Efficiency | expected_steps / actual_steps | Was the workflow bloated? |

### Risk-Based Autonomy Rules

| Trigger | Risk Level | Outcome |
|---------|------------|---------|
| Delivery delay, low-value items | Low | Auto-complete |
| Damaged item > $2,000 | Medium | Request evidence, auto-complete |
| Refund > $5,000 | High | Human approval required |
| VIP + angry / public threat | High | Human approval required |
| Escalation / unknown issue | High | Human approval required |

### Demo Scenarios

| Case | Issue | Risk | Human Approval | Outcome |
|------|-------|------|----------------|---------|
| A | Delivery delay ($149) | Low | Not required | ✅ Auto-completed |
| B | Damaged monitor ($2,499) | Medium | Not required | ✅ Evidence requested, completed |
| C1 | VIP threat ($5,899) | High | Pending (None) | ⏸️ Waiting for human |
| C2 | VIP threat ($5,899) | High | Approved | ✅ Completed |
| C3 | VIP threat ($5,899) | High | Rejected | ❌ Rejected |

---

## Session 21 — Getting Started (Students)

### Prerequisites

- Python 3.10+
- **No API keys needed** — fully deterministic, zero LLM calls
- No new pip packages required (uses only `dataclasses` from stdlib)

### Step 1 — Switch to the Session 21 branch

```bash
git fetch origin
git checkout session21-stateful-agent-workflows
```

### Step 2 — Verify imports (no API key needed)

```bash
python3 -c "
from app.agents.session21.models import SupportCase, WorkflowResult
from app.agents.session21.memory import ShortTermMemory, LongTermMemory
from app.agents.session21.workflow import run_support_workflow
print('Session 21 imports OK')
"
```

**Expected:**
```
Session 21 imports OK
```

### Step 3 — Run the full demo

```bash
python3 -m app.agents.session21.demo
```

---

## Session 21 — Demo Commands

### Run All Five Scenarios (Recommended First Run)

```bash
python3 -m app.agents.session21.demo
```

Runs all five demo scenarios back-to-back plus the memory demonstration. Best for classroom overview.

---

### Case A — Delivery Delay (Low Risk → Auto-Complete)

**What happens:** Customer reports a late order → classified as `delivery_delay` → priority `low` → delivery policy attached → order looked up ($149, in transit) → recommended action: provide tracking update → risk: low → no human approval → auto-completes.

**Look for in output:**
```
🏷️  Issue Type:          delivery_delay
⚡ Priority:            low
⚠️  Risk Level:          low
🧑 Human Approval:      No (not_required)
📊 Status:              completed
Tool Selection Accuracy:  100%
```

**Teaching point:** *"Low-risk, low-value cases run end-to-end without any human involvement. This is the baseline — your agent should handle these autonomously."*

---

### Case B — Damaged Item (High-Value → Evidence Required)

**What happens:** Customer reports a damaged $2,499 monitor → classified as `damaged_item` → policy requires photo evidence for items > $2,000 → recommended action: request evidence then refund → risk: medium → auto-completes with evidence request.

**Look for in output:**
```
🎯 Recommended Action:  request_evidence_then_refund
⚠️  Risk Level:          medium
📨 Final Response:
   ...process your refund once we receive photo evidence of the damage...
```

**Teaching point:** *"The system doesn't auto-refund. It follows policy — items over $2,000 require evidence. This is policy-grounded decision-making."*

---

### Case C — Angry VIP Threat (High Risk → Human Gate)

Three variants show how the human approval gate works:

**C1 (approve=None):** Workflow pauses at `waiting_for_human` — no response drafted yet.
**C2 (approve=True):** Human approves → workflow completes → response drafted.
**C3 (approve=False):** Human rejects → case marked rejected → follow-up response sent.

**Look for in output:**
```
# C1
📊 Status:              waiting_for_human
⏸️  Workflow PAUSED — awaiting human approval

# C2
📊 Status:              completed
✅ Human APPROVED the recommended action

# C3
📊 Status:              rejected
❌ Human REJECTED the recommended action
```

**Teaching point:** *"The human-in-the-loop gate is not a suggestion — it's a synchronous gate. The workflow stops and returns control to the caller. In production, this would be a Slack notification or dashboard action with a callback."*

---

### Memory Demonstration

After all cases run, the demo shows:

```
🧠 Short-Term Memory (active cases in session):
   • CASE-A001: status=completed, issue=delivery_delay
   • CASE-B002: status=completed, issue=damaged_item
   ...

🗄️  Long-Term Memory (customer history — persists across sessions):
   • CUST-001: {..., 'total_interactions': 4, 'last_issue': 'delivery_delay'}
   ...
```

**Teaching point:** *"Short-term memory is session-scoped — it's your working memory. Long-term memory persists — it's how the system learns from past interactions. In production, short-term = Redis, long-term = database."*

---

### Quick Reference — Session 21 All Commands

```bash
# Switch to the correct branch
git checkout session21-stateful-agent-workflows

# Verify imports
python3 -c "from app.agents.session21.workflow import run_support_workflow; print('OK')"

# Run the full demo
python3 -m app.agents.session21.demo
```

---

## Session 21 — Key Takeaways for Students

1. **State ≠ Trace ≠ Memory** — State is where you are now (mutable). Trace is how you got here (append-only). Memory is what you remember across runs (persistent).
2. **Human-in-the-loop is a gate, not a suggestion** — high-risk actions MUST pause for human approval. The workflow returns control to the caller.
3. **Risk-based autonomy** — the system adapts how much autonomy it takes. Low risk = auto-resolve. High risk = human decides.
4. **Policy-grounded decisions** — the agent recommends actions citing retrieved policy. It never invents refund rules.
5. **The system never auto-refunds** — it recommends and drafts a response. Execution requires human sign-off for anything high-risk.
6. **Four metrics tell the story** — tool accuracy, completion, human intervention, and step efficiency give you a complete picture of workflow quality.
7. **Everything is deterministic** — zero LLM calls. Same output every time. Ready for a live classroom.

---

## Session 21 — Common Issues

| Issue | Fix |
|-------|-----|
| `ModuleNotFoundError: No module named 'app.agents.session21'` | Run `git checkout session21-stateful-agent-workflows` from the repo root |
| `Command 'python' not found` | Use `python3 -m app.agents.session21.demo` |
| Output looks different from expected | Session 21 is deterministic — check for local changes with `git status` |
| Step efficiency below 100% | Expected — the trace includes `workflow_start`, `workflow_end`, and gate steps beyond the core "useful" steps |

---

## Session 21 → Session 22 Bridge (LangGraph)

Session 21 builds everything with **plain Python functions and dataclasses**. This is intentional — you need to understand the *concepts* before the framework.

In Session 22, we'll rebuild this workflow using **LangGraph**, which gives you:
- Graph-based workflow definition (visual + executable)
- Built-in state management with typed state schemas
- Native human-in-the-loop via `interrupt()` + `Command(resume=...)`
- Conditional edges and branching
- Persistence and checkpointing out of the box

| Session 21 (Plain Python) | Session 22 (LangGraph) |
|---------------------------|------------------------|
| `SupportCase` dataclass | `TypedDict` state schema |
| Function pipeline | Graph nodes + edges |
| `if/else` branching | Conditional edges |
| `human_approval_gate()` | `interrupt()` + `Command(resume=...)` |
| `ShortTermMemory` dict | `MemorySaver` checkpointer |
| `add_trace()` | Built-in state history |
| `run_support_workflow()` | `graph.invoke()` / `graph.stream()` |

---

## Session 22 — Graph Runtime Engineering with LangGraph

Session 22 converts the Session 21 manual workflow into a **graph runtime** using LangGraph.

### What's New

- **Shared state as runtime contract** — `TypedDict` with append-reducers for audit trails
- **Nodes and conditional routing** — pure functions connected by declarative edges
- **Checkpointing** — `MemorySaver` preserves execution state across interrupts
- **Interrupt and resume** — `interrupt()` + `Command(resume=...)` for true runtime pause
- **Execution inspection** — `graph.get_state(config)` to query state at any point

### New Modules

| Module | Purpose |
|--------|---------|
| `app/agents/session22/state.py` | `SupportWorkflowState` TypedDict + `create_initial_state()` |
| `app/agents/session22/nodes.py` | 5 node functions: classify, policy, risk, draft, finalize |
| `app/agents/session22/graph.py` | `build_graph()`, `compile_graph()`, conditional routing, interrupt node |
| `app/agents/session22/demo_low_risk.py` | Low-risk case — full execution, no interrupt |
| `app/agents/session22/demo_high_risk_interrupt.py` | High-risk case — pauses at human review |
| `app/agents/session22/demo_resume.py` | Full interrupt → resume cycle with human feedback |
| `app/agents/session22/README.md` | Detailed teaching documentation |

### New Dependency

```
langgraph    # Graph runtime framework
```

### Session 22 — Getting Started

```bash
# Switch to the Session 22 branch
git checkout session22_graph_runtime

# Install LangGraph
pip install langgraph
```

### Session 22 — Demo Commands

```bash
# Low-risk case — full execution, no interrupt
python -m app.agents.session22.demo_low_risk

# High-risk case — interrupt at human review
python -m app.agents.session22.demo_high_risk_interrupt

# Full interrupt → resume cycle
python -m app.agents.session22.demo_resume
```

No API keys required — all logic is deterministic.

---

## Session Progression Summary

```
Session 13 → Minimal ReAct loop (single agent, free-text parsing)
Session 14 → Reliable agent (structured JSON, validation, retry, observability)
Session 15 → Multi-agent system (Planner + Executor + Validator + Orchestrator)
Session 16 → Control Layer Part 1 (Trace + Evaluation — observe before controlling)
Session 17 → Control Layer Part 2 (Execution Memory + Adaptive Control)
Session 18 → Plan-Level Intelligence (Plan Validity + Failure Propagation + Replanning)
Session 19 → Decision Layer (Strategy Generation + Constraint Filtering + Selection)
Session 20 → Evaluation & Trace Debugging (Post-decision analysis + Root-cause diagnosis)
Session 21 → Stateful Workflows (Memory + Human-in-the-Loop + Risk-Based Autonomy)
Session 22 → Graph Runtime Engineering (LangGraph StateGraph + Conditional Routing + Checkpoint/Interrupt/Resume)
```

