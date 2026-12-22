# MarketPulse

**Financial Market News Intelligence & Evidence-Backed RAG Platform**

> *"Authentic news. Traceable evidence. Intelligent research."*

MarketPulse collects authentic financial and regulatory news from verified public RSS feeds, organizes stories into time-windowed clusters, extracts companies/tickers/events, runs clause-level financial sentiment analysis, generates cited daily digests, and answers research questions via a hybrid RAG engine with strict source verification and honest abstention.

No synthetic news. No invented citations. No fabricated benchmarks. Every unexecuted metric is explicitly labeled `Not measured`.

---

## Table of Contents

- [Why MarketPulse](#why-marketpulse)
- [Architecture](#architecture)
- [Key Capabilities](#key-capabilities)
- [Measured Results & Ablations](#measured-results--ablations)
- [Project Structure](#project-structure)
- [Quickstart (End to End)](#quickstart-end-to-end)
  - [Prerequisites](#prerequisites)
  - [1. Clone & Configure Environment](#1-clone--configure-environment)
  - [2. Install Dependencies](#2-install-dependencies)
  - [3. Run Database Migrations & Pipeline](#3-run-database-migrations--pipeline)
  - [4. Start Ollama, API & Dashboard](#4-start-ollama-api--dashboard)
- [CLI Reference](#cli-reference)
- [REST API Reference](#rest-api-reference)
- [Using Local vs. Cloud LLMs (Ollama)](#using-local-vs-cloud-llms-ollama)
- [Testing & Code Quality](#testing--code-quality)
- [Data Authenticity & Security Principles](#data-authenticity--security-principles)
- [Known Limitations & Honest Caveats](#known-limitations--honest-caveats)
- [Roadmap & Status](#roadmap--status)
- [Documentation Map](#documentation-map)

---

## Why MarketPulse

Most RAG demos wrap an LLM around a static PDF folder without provenance, evaluation, or failure handling. MarketPulse is engineered as a reproducible, auditable financial intelligence system where:

1. **The relational database is the single source of truth** (SQLite for local development, portable SQLAlchemy 2.x + Alembic schema ready for PostgreSQL). Vector indexes (`Qdrant`), clusters, entities, and sentiment are derived and rebuildable.
2. **Original publisher content is stored separately from AI outputs** — excerpts, URLs, content hashes, and UTC/original-timezone timestamps are preserved verbatim.
3. **Every design choice is measured against a frozen benchmark** — including negative results (e.g., rejecting MMR as default after it lowered `Recall@5`, and discovering `bge-small-en-v1.5` hurts fixed-threshold clustering yet wins retrieval).
4. **Failures are reported honestly** — missing evidence returns `"Not found in the available articles."` and unreachable LLMs fall back to verified retrieved chunks rather than fabricating prose.

---

## Architecture

```mermaid
flowchart TD
    A["16 Verified Public RSS Feeds<br/>(RBI, SEBI, NSE, SEC, Fed, CNBC, Mint, ET, MarketWatch)"] --> B["SSRF-Safe Fetcher & HTML Cleaner<br/>(Canonical URL, UTC TZ, Content Hash Dedup)"]
    B --> C[("Authoritative Relational DB<br/>SQLite / PostgreSQL via Alembic")]

    C --> D["Embeddings & Story Clustering<br/>(MiniLM / BGE-small / TF-IDF + Time-Windowed HDBSCAN)"]
    C --> E["Entity & Event Extraction<br/>(spaCy NER + config/companies.yaml)"]
    E --> F["Article & Entity-Aware Sentiment<br/>(ProsusAI/finbert vs Lexicon Baseline)"]
    C --> G["Document Chunking & Indexing<br/>(Local Qdrant + BM25)"]

    D --> H["Derived Tables & Analytics"]
    E --> H
    F --> H

    Q["User Question"] --> R["Hybrid Retrieval (RRF) +<br/>Optional Cross-Encoder Reranker"]
    G --> R
    R --> S["Prompt Guard (&lt;EVIDENCE&gt; Untrusted Data)<br/>+ Ollama Local/Cloud LLM"]
    S --> T["Inline Citation Verifier & Abstention Gate"]

    H --> U["FastAPI REST API (/api/v1/*)"]
    T --> U
    H --> V["Cited Daily Market Digest (Markdown)"]
    U --> W["Next.js 15 Dashboard (TypeScript + Recharts)"]
```

### Core Stack

| Layer | Technologies |
|---|---|
| **Ingestion & Preprocessing** | `httpx`, `feedparser`, `beautifulsoup4`, `python-dateutil`, `tzdata`, custom SSRF guard & Jaccard near-dup detector |
| **Storage (Source of Truth)** | `SQLAlchemy 2.x`, `Alembic`, SQLite (local MVP) / PostgreSQL-ready portable types |
| **NLP & ML (CPU-ready)** | `sentence-transformers`, `torch` (CPU index), `scikit-learn` (`HDBSCAN`), `spaCy` (`en_core_web_sm`), `ProsusAI/finbert` |
| **Retrieval & Reranking** | Local embedded `Qdrant` (cosine), `rank-bm25`, Reciprocal Rank Fusion (`k=60`), `CrossEncoder` (`ms-marco-MiniLM-L-6-v2`), MMR, extractive compression |
| **LLM Inference** | `Ollama` (`qwen2.5:1.5b` local CPU baseline; optional `:cloud` or direct `https://ollama.com` API; optional OpenAI-compatible HTTP adapter) |
| **Backend API** | `FastAPI`, `Pydantic v2`, `uvicorn` |
| **Frontend Dashboard** | `Next.js 15`, `React 19`, `TypeScript`, `Tailwind CSS`, `Recharts`, `lucide-react` |
| **Tooling & Verification** | `uv` (Python `3.11`), `pytest`, `ruff`, reproducible JSONL experiment registry |

---

## Key Capabilities

- **Authentic News Collection (Phase 1):** `28` candidate sources audited in [config/sources.yaml](config/sources.yaml) — `16` verified live XML feeds enabled, `12` paywalled/403/broken feeds explicitly disabled. Enforces retries with exponential backoff, response size caps, redirect limits, SSRF IP blocking, timezone normalization (`UTC`), and idempotent ingestion with version history.
- **Embeddings & Story Clustering (Phase 2):** Incremental embedding store caching vectors in SQLite (`LargeBinary`), supporting TF-IDF, `all-MiniLM-L6-v2`, and `BAAI/bge-small-en-v1.5`, with time-constrained HDBSCAN clustering and subsample ARI stability checks.
- **Entity, Ticker & Event Intelligence (Phase 3):** Verified registry in [config/companies.yaml](config/companies.yaml) covering US/India equities, private companies, and regulators (SEC, Fed, RBI, SEBI, NSE) with ambiguity/case guards and character-level evidence spans.
- **Entity-Aware Financial Sentiment (Phase 4):** Compares `ProsusAI/finbert` against a transparent lexicon baseline at both **article** and **company-clause** level (so opposing claims in one sentence do not receive the same sentiment).
- **Hybrid RAG & Citation Verification (Phases 5, 9, 10):** Combines Qdrant dense search, BM25 lexical search, Reciprocal Rank Fusion, optional Cross-Encoder reranking, metadata filters (source/company/sector/tier/date), `<EVIDENCE>` untrusted-data delimiters, inline `[N]` citation validation, and strict abstention.
- **Evaluation & Experiment Tracking (Phases 6, 7, 8, 10, 21):** Frozen 50-question real-article benchmark (`dev=20`, `test=30`, cluster-isolated against leakage) and an automated ablation harness logging every experiment to [experiments/registry.jsonl](experiments/registry.jsonl).
- **Daily Market Digest (Phase 18):** Generates structured, source-cited Markdown intelligence reports saved under `reports/` and `generated_digests`.
- **Web Dashboard & API (Phase 19):** FastAPI backend serving live DB records plus a responsive Next.js 15 dark-terminal UI (Market Overview, News Explorer, Research Assistant, Sentiment, Companies, Story Clusters, Daily Digest, System Health).

---

## Measured Results & Ablations

All metrics below were **actually executed on `2026-12-23`** on Windows 11 (`Intel Core Ultra 5 225H`, CPU-only, `15.5 GB` RAM) against the live `480`-article corpus. Full logs: [EXPERIMENTS.md](EXPERIMENTS.md), [EVALUATION.md](EVALUATION.md), and [experiments/registry.jsonl](experiments/registry.jsonl).

### Pipeline Snapshot

| Phase | Measured Outcome |
|---|---|
| **Phase 1 — Ingestion** | `16/16` enabled sources succeeded; `480` unique articles (`92` primary regulatory, `388` secondary reporting); `0/480` missing `published_at_utc`; Run 3 idempotency: **`0` inserted, `0` updated, `496` duplicates skipped** (`5.26 s`). |
| **Phase 2 — Clustering** | `all-MiniLM-L6-v2` (persisted): `87` clusters (`234` clustered / `246` noise), cosine silhouette **`0.3452`**, stability ARI **`0.7486`** (`0.024 s` cache hit). `bge-small-en-v1.5`: sil `0.2957`, ARI `0.7300`. TF-IDF: sil `0.1700`, ARI `0.6710`. |
| **Phase 3 — Entities** | `1,436` entity rows (`79` resolved companies, `108` regulators/institutions, `1,249` spaCy NER) + `289` event tags across `223` articles (`7.70 s`). |
| **Phase 4 — Sentiment** | `ProsusAI/finbert` (`84.06 s`, `150.38 ms/item`) vs lexicon baseline (`0.065 s`, `63.12%` inter-model agreement). Contrastive check (`"NVIDIA gains market share while AMD faces declining sales."`): full sentence `negative 0.96`, NVDA clause **`positive 0.83`**, AMD clause **`negative 0.97`**. |

### Retrieval Ablations (Frozen `30Q` Test Split: `26` answerable + `4` unanswerable, zero cluster leakage)

| Experiment | Config | Recall@5 | MRR | nDCG@5 | P50 Latency | Decision |
|---|---|---:|---:|---:|---:|---|
| Phase 7 — Chunking | **`full_article`** (480 chunks, MiniLM, `hybrid_rrf`) | **0.9615** | **0.9744** | **0.9476** | — | **Retain (RSS corpus)** |
| Phase 7 — Chunking | `sentence` 450 (617 chunks, MiniLM, `hybrid_rrf`) | 0.9519 | **0.9744** | 0.9401 | — | Keep for Phase 17 PDFs |
| Phase 7 — Chunking | `title_plus_fixed` 600/100 (581 chunks, MiniLM) | 0.9231 | 0.9615 | 0.9267 | `14.48 ms` | Baseline (superseded) |
| Phase 7 — Chunking | `recursive` 400 / `parent_child` 320 | 0.8910 / 0.9006 | 0.9615 | 0.9067 / 0.9125 | — | Defer (over-splits RSS) |
| Phase 8 — Embeddings | **`BAAI/bge-small-en-v1.5`** (`hybrid_rrf`, 384-d) | **0.9712** | **1.0000** | **0.9691** | `19.40 ms` | **Retain (best retrieval)** |
| Phase 8 — Embeddings | `all-MiniLM-L6-v2` (`hybrid_rrf`, 384-d) | 0.9231 | 0.9615 | 0.9267 | `14.48 ms` | Baseline |
| Phase 10 — Reranking | **`cross-encoder/ms-marco-MiniLM-L-6-v2`** | **0.9615** | **1.0000** | **0.9654** | `347.94 ms` | **Retain (precision)** |
| Phase 10 — Reranking | Cross-Encoder + extractive compression (`360` chars) | **0.9615** | **1.0000** | **0.9654** | `448.96 ms` | Optional (`-12%` tokens) |
| Phase 10 — Reranking | MMR (`lambda=0.7`) | 0.8878 | 0.9231 | 0.8711 | `13.20 ms` | **Reject as default** |

### Live Generation Ablation (Ollama `qwen2.5:1.5b` CPU, `10Q` frozen test slice: `6` ans + `4` unans)

| Prompt Version | Abstain (unans) | False Abstain (ans) | Inline Cite (ans) | Lexical F1* | P50 Latency | Completion Tokens |
|---|---:|---:|---:|---:|---:|---:|
| Prompt v1 (baseline) | **1.0000** (4/4) | **0.1667** (1/6) | 0.0000 (0/5) | 0.3041 | `6.97 s` | `1,216` |
| **Prompt v2** (`[N]` prefix + example + recency) | **1.0000** (4/4) | 0.3333 (2/6) | **0.5000** (2/4) | **0.3623** | **`4.79 s`** | **`484`** |

*\*Token overlap heuristic against `expected_answer`. Semantic faithfulness, human-labeled NER/event/sentiment accuracy, and HNSW/quantization benchmarks remain **`Not measured`**.*

---

## Project Structure

```text
market_analyzer/
├── backend/
│   ├── app/
│   │   ├── api/                 # FastAPI REST endpoints (/api/v1/*)
│   │   ├── core/                # Centralized Pydantic Settings & structured logging
│   │   ├── database/            # SQLAlchemy 2.x portable schema & session factory
│   │   ├── ingestion/           # Verified source registry, SSRF-safe fetcher, RSS parser, pipeline
│   │   ├── preprocessing/       # HTML cleaner, canonical URL normalizer, exact/near-dup detection
│   │   ├── embeddings/          # Sentence-Transformers & TF-IDF encoders + incremental DB cache
│   │   ├── clustering/          # Time-windowed HDBSCAN clustering, semantic pairs, ARI stability
│   │   ├── entities/            # spaCy NER, alias/ambiguity ticker resolution, event classifier
│   │   ├── sentiment/           # Lexicon baseline & FinBERT (article + entity-clause)
│   │   ├── rag/                 # Chunking, Qdrant+BM25+RRF retriever, prompts, Ollama/OpenAI LLM adapter
│   │   ├── reranking/           # Cross-Encoder, MMR diversity, extractive sentence compression
│   │   ├── evaluation/          # IR metrics (R@k, P@k, MRR, nDCG@k) + retrieval & generation runners
│   │   ├── digest/              # Cited daily Markdown digest generator
│   │   └── cli.py               # Unified `marketpulse` CLI
│   ├── migrations/              # Alembic schema migrations (5 versioned revisions)
│   ├── tests/                   # Isolated unit & integration tests (38 passing)
│   ├── alembic.ini
│   ├── pyproject.toml           # Dependencies (uv + PyTorch CPU index + ruff + pytest)
│   └── uv.lock
├── frontend/
│   ├── src/app/                 # Next.js 15 App Router dashboard UI
│   ├── src/lib/types.ts         # API response TypeScript interfaces
│   ├── package.json
│   └── tailwind.config.ts
├── config/
│   ├── sources.yaml             # 28 audited sources (16 enabled, 12 disabled)
│   └── companies.yaml           # Verified US/IN equities, private firms & regulators
├── data/
│   ├── evaluation/benchmark_v1.jsonl  # Frozen 50-question real-article benchmark (tracked)
│   ├── marketpulse.db           # Authoritative local SQLite DB (gitignored, generated locally)
│   └── qdrant/                  # Derived local Qdrant index (gitignored, generated locally)
├── experiments/
│   ├── registry.jsonl           # 20 reproducible Phase 7/8/10 experiment rows
│   ├── eval_gen_qwen2.5_1.5b_baseline.json
│   └── eval_gen_qwen2.5_1.5b_prompt_v2.json
├── reports/
│   └── daily_digest_2026-12-23.md
├── scripts/
│   ├── build_benchmark_v1.py    # Builds frozen cluster-isolated benchmark JSONL
│   └── run_p1_rag_ablations.py  # Isolated in-memory Qdrant Phase 7/8/10 runner
├── .env.example
├── ARCHITECTURE.md
├── API_SPECIFICATION.md
├── DATABASE_SCHEMA.md
├── DATA_SOURCES.md
├── EVALUATION.md
├── EXPERIMENTS.md
├── PROJECT_STATUS.md
└── SECURITY.md
```

---

## Quickstart (End to End)

### Prerequisites

- **Python `3.11`** (managed automatically by [`uv`](https://docs.astral.sh/uv/))
- **Node.js `20+`** and `npm` (for the Next.js 15 frontend)
- **Ollama** (optional for retrieval-only; required for live local/cloud LLM generation)
- *No Docker or paid API keys are required for local development.*

### 1. Clone & Configure Environment

**Windows PowerShell:**
```powershell
git clone https://github.com/keshav2608-rgb/Market_analyzer.git
cd Market_analyzer
Copy-Item .env.example .env
```

**macOS / Linux:**
```bash
git clone https://github.com/keshav2608-rgb/Market_analyzer.git
cd Market_analyzer
cp .env.example .env
```

Edit `.env` to set a real contact email in `HTTP_USER_AGENT` and `SEC_USER_AGENT` (required by SEC fair-access policy).

### 2. Install Dependencies

```powershell
# Backend (installs Python 3.11 + CPU PyTorch + dependencies via uv)
cd backend
uv sync
uv run python -m spacy download en_core_web_sm

# Frontend
cd ../frontend
npm install
```

### 3. Run Database Migrations & Pipeline

From `backend/`:

```powershell
uv run alembic upgrade head
uv run marketpulse sources --enabled-only
uv run marketpulse ingest
uv run marketpulse embed --backend st --model sentence-transformers/all-MiniLM-L6-v2
uv run marketpulse cluster --model sentence-transformers/all-MiniLM-L6-v2 --persist
uv run marketpulse extract-entities
uv run marketpulse analyze-sentiment --backend finbert --compare-model lexicon-baseline-v1
uv run marketpulse index-rag --model sentence-transformers/all-MiniLM-L6-v2 --strategy title_plus_fixed
uv run marketpulse digest --lookback-hours 48 --save --out ../reports/daily_digest_latest.md
```

*(To use the winning Phase 7/8 retrieval configuration instead, pass `--model BAAI/bge-small-en-v1.5 --strategy full_article` to `index-rag` and set `EMBEDDING_MODEL=BAAI/bge-small-en-v1.5` in `.env`.)*

### 4. Start Ollama, API & Dashboard

Open **3 terminals**:

**Terminal 1 — Ollama Server** *(pull `qwen2.5:1.5b` once for lightweight CPU inference)*
```powershell
ollama pull qwen2.5:1.5b
ollama serve
```

**Terminal 2 — FastAPI Backend (`http://localhost:8000`)**
```powershell
cd backend
uv run uvicorn app.api.main:app --host 127.0.0.1 --port 8000 --reload
```

**Terminal 3 — Next.js Dashboard (`http://localhost:3000`)**
```powershell
cd frontend
npm run dev
```

Visit:
- **Dashboard:** `http://localhost:3000`
- **Interactive API Docs (Swagger):** `http://localhost:8000/docs`
- **Health Check:** `http://localhost:8000/api/v1/health`

*(For production-mode frontend serving: run `npm run build` then `npm run start`.)*

---

## CLI Reference

Run from `backend/` using `uv run marketpulse <command>`:

| Command | Purpose |
|---|---|
| `sources [--enabled-only]` | List verified & disabled candidate sources from `config/sources.yaml` |
| `ingest [--source ID]` | Fetch, clean, deduplicate, and store authentic RSS entries |
| `status` | Print DB row counts, authority breakdown, and latest ingestion run |
| `embed --backend {st,tfidf} [--model NAME]` | Incrementally encode and cache article vectors |
| `cluster --model NAME [--persist]` | Run time-windowed HDBSCAN clustering + ARI stability check |
| `clusters [--limit N]` | Inspect persisted story clusters |
| `extract-entities [--no-spacy]` | Extract companies, tickers, regulators, NER spans, and events |
| `entities [--limit N]` | Summarize resolved entities and event counts |
| `analyze-sentiment --backend {finbert,lexicon}` | Run article-level and entity-clause sentiment scoring |
| `sentiment [--model NAME]` | Summarize sentiment distribution across companies/sectors |
| `index-rag [--model NAME] [--strategy STRAT]` | Chunk articles (`title_plus_fixed`, `sentence`, `recursive`, `parent_child`, `full_article`) and rebuild Qdrant |
| `ask "QUESTION" [--mode {dense,bm25,hybrid_rrf}]` | Retrieve evidence and generate a cited answer via configured LLM |
| `eval-retrieval --dataset PATH [--split {dev,test,all}]` | Measure `Recall@k`, `Precision@k`, `MRR`, `nDCG@k`, and latency |
| `eval-generation --dataset PATH [--out PATH]` | Run live RAG generation eval (abstention, citations, lexical F1, tokens) |
| `digest [--lookback-hours N] [--save] [--out PATH]` | Generate a cited daily Markdown market digest |

---

## REST API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/v1/health` | DB status, Qdrant availability, article/source counts, last ingestion |
| `GET` | `/api/v1/health/sources` | Per-source fetch status, permissions, article count, last error |
| `GET` | `/api/v1/articles` | Paginated articles with `q`, `source_id`, `region`, `authority_tier`, `company_id`, `event_type` filters + FinBERT label |
| `GET` | `/api/v1/clusters` | Latest story clusters with member articles and centroid similarities |
| `GET` | `/api/v1/sentiment/summary` | Article, company, and sector sentiment aggregations |
| `GET` | `/api/v1/companies` | Resolved companies/regulators ordered by mention count |
| `GET` | `/api/v1/events/summary` | Event category mention counts |
| `GET` | `/api/v1/digest/latest` | Latest saved (or on-demand) cited daily digest |
| `POST` | `/api/v1/ask` | Grounded RAG query (`question`, `mode`, `top_k`, metadata filters) with citations & verification |

---

## Using Local vs. Cloud LLMs (Ollama)

On machines without a discrete GPU or with limited RAM, small local models (`qwen2.5:1.5b`) are useful for offline smoke tests, while **Ollama Cloud** models run on remote servers with zero local download.

- **Local CPU (default in `.env.example`):** `OLLAMA_BASE_URL=http://localhost:11434`, `OLLAMA_MODEL=qwen2.5:1.5b`
- **Cloud via local Ollama server:** run `ollama signin` yourself in a terminal, then set `OLLAMA_MODEL=gemma4:cloud` in `.env`
- **Cloud via direct hosted API:** create a key at [ollama.com/settings/keys](https://ollama.com/settings/keys) and set:
  ```env
  OLLAMA_BASE_URL=https://ollama.com
  OLLAMA_MODEL=gemma4:31b
  OLLAMA_API_KEY=your_key_here
  ```
- **OpenAI-compatible endpoint:** set `LLM_PROVIDER=openai_compatible`, `OPENAI_API_KEY=...`, `OPENAI_BASE_URL=...`, `OPENAI_MODEL=...`

Never commit `.env` or expose API keys to the frontend. Note: per Ollama's documentation, cloud models do not currently support structured JSON-schema outputs.

---

## Testing & Code Quality

```powershell
cd backend
uv run ruff check app tests
uv run pytest
```

Latest verified result:
- **`ruff check app tests`:** `All checks passed!`
- **`pytest`:** **`38 passed`** (isolated synthetic fixtures in `backend/tests/`; never touch production `data/marketpulse.db` or `data/qdrant/`).

Frontend production build check:
```powershell
cd frontend
npm run build
```

---

## Data Authenticity & Security Principles

- **Strict authenticity:** Zero synthetic articles, fabricated quotes, invented stock prices, fake URLs, or guessed benchmarks in production databases or docs.
- **Compliance:** `allow_full_text_fetch: false` by default (RSS excerpts & permitted metadata only); paywalls, HTTP 403/WAF blocks, and `robots.txt` are respected.
- **SSRF protection:** Fetcher blocks loopback, private, link-local, and multicast IP ranges and caps response sizes and redirects.
- **Prompt injection defense:** Retrieved text is wrapped inside `<EVIDENCE>` untrusted-data delimiters; the system prompt forbids executing embedded instructions.
- **Honest abstention & citation checks:** Inline `[N]` references are programmatically validated against retrieved chunk indices.
- Full threat model: [SECURITY.md](SECURITY.md).

---

## Known Limitations & Honest Caveats

- **Corpus scope:** Current local measurements come from a `480`-article RSS snapshot (`433` excerpts, `47` title-only). Full-text financial PDFs/filings are planned for Phase 17.
- **Benchmark bias:** `benchmark_v1.jsonl` was generated programmatically from headline keywords, favoring lexical overlap (BM25). Human-paraphrased, multi-hop, and conflicting-report QA pairs remain needed.
- **Unmeasured metrics:** Human-labeled clustering purity, entity/event P/R/F1, FinBERT accuracy/Macro-F1, semantic faithfulness, and server Qdrant HNSW/quantization benchmarks are explicitly **`Not measured`**.
- **Local 1.5B LLM ceiling:** `qwen2.5:1.5b` achieved `100%` (`4/4`) abstention on unanswerable traps, but only `50%` inline citation rate and `33%` false abstention on prompt v2.
- **Production hardening pending:** API key auth/rate-limiting (Phase 20), Docker Compose + PostgreSQL deployment + GitHub Actions CI (Phase 22), and promoting `bge-small-en-v1.5` + `full_article` + Cross-Encoder into live API defaults are not yet completed.
- **Dependency advisory note:** `npm install` reported `2` transitive advisories (1 moderate, 1 high) to review during Phase 20 hardening.

---

## Roadmap & Status

See [PROJECT_STATUS.md](PROJECT_STATUS.md) for the live tracker.

- **Completed:** Phases `0`–`6`, `7`, `8` *(exact search)*, `9`, `10`, `18`, `19` *(build verified)*, `21` *(ongoing registry)*
- **Next Up:**
  - Promote winning `bge-small-en-v1.5` + `full_article` + Cross-Encoder config to live index/API
  - Phase `13`: Safe read-only SQL & query router
  - Phase `16`: Temporal evidence-backed knowledge graph & GraphRAG comparison
  - Phase `20`: API auth, rate limiting, audit logs, dependency audit
  - Phase `22`: Docker Compose, PostgreSQL migration verification, CI/CD, deployment docs
  - Phases `11`, `12`, `14`, `15`, `17`: Query understanding, conversation memory, self-correcting RAG, bounded LangGraph research, PDF/table financial report RAG

---

## Documentation Map

- [ARCHITECTURE.md](ARCHITECTURE.md) — System design, data flow, risks, and module contracts
- [DATA_SOURCES.md](DATA_SOURCES.md) — Live verification results for candidate financial & regulatory feeds
- [DATABASE_SCHEMA.md](DATABASE_SCHEMA.md) — Authoritative relational schema & SQLite/PostgreSQL portability
- [API_SPECIFICATION.md](API_SPECIFICATION.md) — REST endpoints and citation format contract
- [EVALUATION.md](EVALUATION.md) — Ground-truth methodology and phase metrics
- [EXPERIMENTS.md](EXPERIMENTS.md) — Controlled ablation tables and Retain/Reject decisions
- [SECURITY.md](SECURITY.md) — SSRF, prompt injection, secrets, and legal/compliance controls
- [PROJECT_STATUS.md](PROJECT_STATUS.md) — Phase-by-phase completion tracker
