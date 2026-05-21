# InsightPDF — Intelligent PDF Search & Answers

A fully local Retrieval-Augmented Generation system for semantic search and AI-powered answers over your PDF documents. Ask questions in natural language; get grounded answers with source citations.

---

## Architecture

```
data/*.pdf
    │
    ▼  pdf_loader.py        pypdf · page-by-page extraction → PageRecord
    │
    ▼  text_processing.py   clean text · chunking (3 strategies) → ChunkRecord
    │                       drops pages < 100 chars, chunks < 80 chars
    ▼  embedding.py         SentenceTransformer BAAI/bge-small-en-v1.5 · batched
    │
    ▼  vector_store.py      Qdrant upsert · UUID5 IDs · fingerprint dedup
    │
  Qdrant (Docker) ◄──────── ingest.py  (CLI, supports --strategy flag)
    │                      default session uses the main docker-compose instance
    │                      each user session creates its own isolated Qdrant container
    │
    ▼  search.py            embed query · ANN · 3× over-fetch · dedup
    │
    ▼  rag.py               context window · LLM call → RagAnswer + citations
    │
    ▼  llm.py               Anthropic / OpenAI / Gemini · provider dispatch
    │
    ▼  ui.py                Streamlit RAG assistant  →  http://localhost:8501
         └── pages/
               ├── 2_Monitoring.py         Live query telemetry dashboard
               └── 3_Chunking_Comparison.py  Strategy comparison visualisation

Evaluation
    ▼  eval.py              Retrieval eval: hit rate · avg score · latency · sweep
    ▼  ragas_eval.py        RAGAS eval: faithfulness · answer relevancy · recall · precision
    ▼  chunking_eval.py     Chunking strategy comparison (fixed / sentence / paragraph)
                            Holds all other params constant — only chunking changes

CI / Automation
    ▼  .github/workflows/ci.yml  GitHub Actions · install · lint/smoke checks · pytest
```

The app runs Qdrant in Docker. The default workspace uses the main `docker compose` Qdrant container, and every additional user session spins up its own separate Qdrant Docker container so documents, vectors, and retrieval stay isolated per session.

---

## Quick Start

If setup is already done:

```bash
source .venv/bin/activate
docker compose up -d
streamlit run app/Home.py
```

Open http://localhost:8501. The sidebar shows **Home**, **Monitoring**, and **Chunking Insights**.

---

## Full Setup

### 1. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

The embedding model (`all-MiniLM-L6-v2`, ~90 MB) is downloaded on first use.

### 3. Start Qdrant

```bash
docker compose up -d
```

Dashboard: http://localhost:6333/dashboard

### 4. Configure environment

```bash
cp .env.example .env
# Edit .env — set LLM_PROVIDER and the matching API key:
#   LLM_PROVIDER=anthropic  →  ANTHROPIC_API_KEY=sk-ant-...
#   LLM_PROVIDER=openai     →  OPENAI_API_KEY=sk-...
#   LLM_PROVIDER=gemini     →  GEMINI_API_KEY=AIzaSy...
```

Without an API key the app runs in **retrieval-only mode** — search still works but no LLM answer is generated.

### 5. Ingest PDFs

```bash
python -m app.ingest --rebuild
```

---

## Evaluation

### RAGAS evaluation

Scores the full pipeline (same code path as the UI) with four LLM-as-judge metrics:
faithfulness, answer relevancy, context recall, and context precision.

```bash
# Full run — all 12 questions, appends to eval/ragas_results.jsonl
python -m app.ragas_eval

# Quick 3-question check
python -m app.ragas_eval --limit 3

# Retrieval only — no LLM calls
python -m app.ragas_eval --dry-run

# Poison Q1 context with irrelevant text — shows RAGAS detects bad answers
python -m app.ragas_eval --simulate-staleness
```

### Parameter sweep

Grid-searches `score_threshold × top_k` across the 12 questions (pure retrieval, no LLM cost):

```bash
python -m app.eval --sweep
```

Prints hit-rate and avg-score grids, recommends the best operating point, and saves results to `eval/sweep_results.json`.

### Compare runs over time

```bash
python -m app.eval --compare 5    # side-by-side table of the last 5 runs
```

### Chunking strategy comparison

Compares three chunking algorithms while holding every other parameter constant
(chunk size, overlap, embedding, LLM, top_k, threshold, questions).

| Strategy | Description |
|---|---|
| `paragraph` | Accumulates whole paragraphs — best for lecture slides (default) |
| `sentence` | Accumulates sentences — never cuts mid-sentence, misses paragraph grouping |
| `fixed` | Character sliding window — naive baseline, cuts arbitrarily |

```bash
# Step 1: build a separate collection per strategy (once)
python -m app.ingest --rebuild --strategy fixed     --collection course_material_fixed
python -m app.ingest --rebuild --strategy sentence  --collection course_material_sentence
python -m app.ingest --rebuild --strategy paragraph --collection course_material_paragraph

# Step 2: compare (retrieval metrics only — fast, no LLM cost)
python -m app.chunking_eval --no-reindex --dry-run

# Step 2 (alternative): include RAGAS scores, limit to 3 questions
python -m app.chunking_eval --no-reindex --limit 3
```

Results are saved to `eval/chunking_comparison.json` and displayed in the **Chunking Comparison** page of the UI.

### Monitoring

Every query submitted through the UI is logged to `monitoring/queries.jsonl` (timestamp, score, latency, chunks retrieved). The **Monitoring** page in the UI sidebar shows live charts — score over time, latency distribution, recent query table.

---

## Configuration

All settings live in `app/config.py` and can be overridden via `.env`.

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `anthropic` | `anthropic`, `openai`, or `gemini` |
| `LLM_MODEL` | `claude-sonnet-4-6` | Model name for the chosen provider |
| `ANTHROPIC_API_KEY` | — | Required for Anthropic |
| `OPENAI_API_KEY` | — | Required for OpenAI |
| `GEMINI_API_KEY` | — | Required for Gemini |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant endpoint |
| `COLLECTION_NAME` | `course_material` | Default Qdrant collection |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |
| `SCORE_THRESHOLD` | `0.30` | Min cosine similarity (sweep-calibrated) |
| `DEFAULT_TOP_K` | `10` | Chunks retrieved per query |
| `CHUNK_SIZE` | `800` | Characters per chunk |
| `CHUNK_OVERLAP` | `150` | Overlap between adjacent chunks |
| `MAX_CONTEXT_CHARS` | `6000` | Max characters fed to the LLM |
| `TEMPERATURE` | `0.1` | LLM sampling temperature |

> **Gemini free tier:** rate-limited to 5 requests/minute. Use `--limit 3` for RAGAS eval or `--dry-run` for the chunking comparison to stay within quota. The app retries automatically on 429 errors.

---

## Project Layout

```
RAGOps/
├── app/
│   ├── config.py               Central settings (pydantic-settings, .env)
│   ├── models.py               Shared data models
│   ├── pdf_loader.py           PDF → PageRecord
│   ├── text_processing.py      Text cleaning + chunking (paragraph / sentence / fixed)
│   ├── embedding.py            SentenceTransformer singleton
│   ├── vector_store.py         Qdrant client + batched upsert
│   ├── ingest.py               CLI: 4-step ingest pipeline (--strategy, --collection)
│   ├── search.py               Semantic search → SearchResult list
│   ├── llm.py                  Anthropic / OpenAI / Gemini provider dispatch
│   ├── rag.py                  RAG orchestration → RagAnswer
│   ├── upload.py               PDF upload handler (user documents)
│   ├── eval.py                 CLI: retrieval eval + parameter sweep + run compare
│   ├── ragas_eval.py           CLI: full RAGAS evaluation
│   ├── chunking_eval.py        CLI: chunking strategy comparison
│   ├── ui.py                   Streamlit RAG assistant (main page)
│   └── pages/
│       ├── 2_Monitoring.py     Query telemetry dashboard
│       └── 3_Chunking_Comparison.py  Strategy comparison visualisation
├── data/                       Place PDFs here
├── eval/
│   ├── questions.jsonl         12 evaluation questions with ground truth
│   ├── results.jsonl           Written by eval.py
│   ├── ragas_results.jsonl     Written by ragas_eval.py (append-only, timestamped)
│   ├── sweep_results.json      Written by eval.py --sweep
│   └── chunking_comparison.json  Written by chunking_eval.py
├── monitoring/
│   └── queries.jsonl           Written by the UI on every query
├── tests/
│   ├── test_text_processing.py
│   └── test_rag.py
├── docker-compose.yml
├── .env.example
├── requirements.txt
└── pyproject.toml
```

---

## Running Tests

```bash
pytest tests/ -v
```

49 tests covering: text cleaning, all three chunking strategies, chunk validation, deterministic UUID generation, fingerprint deduplication, prompt formatting, citation extraction, and graceful empty-retrieval handling.

---

## CI Insights

GitHub CI results live in the repository's **Actions** tab:

`https://github.com/praunniklaus/RAGOps/actions`

The workflow is defined in `.github/workflows/ci.yml` and currently runs:

- unit tests
- full PDF ingest into Qdrant
- retrieval evaluation gate (`python -m app.eval --dry-run --min-hit-rate 0.6`)

If you open a pull request, the same CI status also appears directly in the PR under **Checks**. For a specific commit, open the commit on GitHub and inspect its status checks there.

---

## Design Decisions

**Paragraph-aware chunking (default)** — Groups whole paragraphs up to `chunk_size` before flushing, with sentence-boundary fallback for overlong paragraphs. Prevents mid-sentence cuts and stops title-only slides from producing useless chunks. The `sentence` and `fixed` strategies are included as controlled baselines for evaluation — they share the same size/overlap settings so the comparison isolates the chunking algorithm.

**Deterministic ingestion** — Each chunk gets a UUID5 from `(source, page, chunk_index)`. Re-running ingest with the same PDFs is always a no-op.

**Local vector DB** — Qdrant in Docker with a bind-mounted volume. No cloud dependency; data survives restarts.

**Source-grounded generation** — The system prompt forbids the LLM from inventing facts. `RagAnswer` carries both raw contexts and extracted citations so the UI renders them separately.

**Prompt caching** — When using Anthropic, the static system prompt is tagged `cache_control: ephemeral`, reducing latency on repeated queries.

**RAGAS as a pipeline test** — `ragas_eval.py` calls `answer_question()` rather than a separate chain, so evaluation exercises the exact same code path as the UI. Results are append-only with a `run_id` and `config_snapshot` for longitudinal comparison.

**Query monitoring** — Every UI query is appended to `monitoring/queries.jsonl` (non-blocking, never raises). The Monitoring page reads this file with a 10-second cache and shows live charts without any external observability stack.

---

## Known Limitations

- `pypdf` may lose content from diagrams, tables, and image-heavy slides.
- No OCR — scanned PDFs yield no text.
- No reranker — ANN retrieval alone determines ordering.
- No conversation memory — each query is independent.
- `all-MiniLM-L6-v2` scores top out around 0.65. A larger model (`all-mpnet-base-v2`, `BAAI/bge-large-en-v1.5`) would improve retrieval quality; update `EMBEDDING_MODEL` and `EMBEDDING_DIM` in `.env`, then re-run `python -m app.ingest --rebuild`.
