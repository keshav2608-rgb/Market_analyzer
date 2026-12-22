# MarketPulse — Architecture & Technical Plan

> Phase 0 — Approved-pending architectural blueprint. No application code is implemented yet.

## 1. Design Summary

- **Building**: A modular monolith financial news intelligence and cited-RAG platform that ingests authentic RSS/official regulatory feeds into a relational source-of-truth database, enriches articles with embeddings, story clusters, entities, and entity-aware sentiment, and answers historical questions strictly from retrieved evidence with verifiable URL citations.
- **Not building**: Fabricated news, live brokerage/trading execution, investment advice, paywall bypasses/scrapers, premature microservices, or speculative infrastructure before Phase 1 proves ingestion reliability.
- **Chosen approach**: **Modular Monolith + Authoritative Relational DB (SQLite MVP → PostgreSQL prod) + Rebuildable Derived Indexes (Qdrant local/server, BM25, Neo4j later)**.
- **Minimal alternative considered**: Single-script SQLite + Streamlit + keyword search. Rejected as the long-term target because semantic retrieval, citations, reproducible evaluation, and REST API separation are core requirements—but Phases 1–4 deliberately use zero external services (no Docker, no Redis, no Neo4j, no API keys).
- **Close tradeoff (SQLite vs PostgreSQL in Phase 1)**: Docker is not installed locally. Starting on SQLite via SQLAlchemy 2.x + Alembic lets Phase 1 run immediately with zero setup, while portable column types keep PostgreSQL migration low-risk for Phase 5+/22.

## 2. System Data Flow

```text
Verified RSS & Official Feeds (config/sources.yaml)
              |
              v
  [Ingestion Service]  (rate-limit, timeout, retry, SSRF guard, robots check)
              |
              v
  [Cleaning & Normalization]  (HTML strip, URL canonicalization, TZ-aware dates)
              |
              v
  [Deduplication & Versioning]  (SHA-256 content hash, canonical URL, near-dup)
              |
              v
  +-----------------------------------+
  | Relational DB (SOURCE OF TRUTH)   |  SQLite (local MVP) -> PostgreSQL (prod)
  | Original content kept SEPARATE    |  from AI-derived tables
  +-----------------------------------+
       |              |              |
       v              v              v
  [ML Pipeline]   [Derived Index]  [Derived Graph]
  - Embeddings    - Qdrant (vec)   - Neo4j (Phase 16)
  - HDBSCAN       - BM25 (kw)      - Temporal edges
  - spaCy NER     (rebuildable)    (evidence-linked)
  - FinBERT
       |              |              |
       +--------------+--------------+
                      |
                      v
  [Hybrid Retrieval + Reranking + Evidence Verification]
                      |
                      v
  [Grounded LLM Adapter]  (Ollama local default; OpenAI/Anthropic/Gemini optional)
                      |
                      v
  [FastAPI Backend] ---> [Next.js Dashboard / CLI / Scheduled Digest]
```

## 3. Authoritative vs. Derived Data Ownership

| Store | Role | Rebuildable? | Phase Introduced |
|---|---|---|---|
| SQLite → PostgreSQL | **Authoritative Source of Truth** (sources, raw excerpts, versions, dedup, entities, sentiment, eval sets, citations, audit logs) | No (backup required) | Phase 1 |
| Qdrant (local disk → server) | Derived vector index for chunks | Yes, from DB | Phase 5 |
| BM25 / FTS index | Derived lexical search index | Yes, from DB | Phase 9 |
| Neo4j | Derived temporal knowledge graph | Yes, from DB | Phase 16 |

**Provenance invariant**: Original feed fields (`title`, `original_url`, `raw_excerpt`, `published_at_raw`, `published_at_utc`, `fetched_at_utc`) are NEVER overwritten by LLM outputs. Article edits create rows in `article_versions`.

## 4. Fragile Assumptions & Attack Angles

| Risk / Attack | Failure Mode | Architectural Defense |
|---|---|---|
| **Premise collapse**: Publishers restrict full text / block bots | `marketwatch.com` blocks crawling via `robots.txt`; BS/Moneycontrol return HTTP 403; CNBC/ET/Mint RSS only return 85–280 char excerpts. If deep QA assumes full articles, answers may say `"Not found in the available articles."` frequently. | Keep excerpts + official regulatory feeds (RBI ~1532 chars, SEC, Fed, SEBI). Explicitly label `content_status='rss_excerpt_only'`. Never fabricate missing context or bypass blocks. Add PDF/filing ingestion in Phase 17 for deep numerical QA. |
| **Timestamp ambiguity** | RBI omits timezone (`19:10:00`); SEBI uses date-only (`22 Dec, 2026 +0530`). | Store `published_at_raw`, `published_at_utc` (nullable), `published_tz_source`, and `timestamp_precision`. Never silently replace missing `published_at` with `fetched_at`. |
| **Dependency failure (RSS outage / LLM down)** | Feed returns 5xx/403/malformed XML; Ollama unreachable. | Per-source isolation, exponential backoff, `ingestion_runs` failure logs, stale-data indicators in API/UI. |
| **Python 3.13 wheel gaps** | Default system Python is `3.13.15`; ML libraries (`torch`, `spacy`, `hdbscan`) may fail to install. | Pin development environment to **Python 3.11.15** (already available via `uv`). |
| **Scale (10× articles)** | Single-process ingestion/embedding slows down. | Incremental fetch by canonical URL/hash, batched embeddings, SQLite→PostgreSQL switch before concurrency exceeds single-writer comfort. |
| **Rollback cost** | Bad migration, bad clustering, or broken index. | Alembic reversible migrations; derived indexes wipe-and-rebuild from DB; `article_versions` preserves original snapshots. |

## 5. Phase 1 Module Interfaces (No speculative abstractions)

- `backend/app/core/config.py`: Pydantic Settings reading `.env` and `config/sources.yaml`.
- `backend/app/core/logging.py`: Structured JSON/console logging with run IDs.
- `backend/app/ingestion/registry.py`: Loads & validates `SourceConfig` entries from `config/sources.yaml`.
- `backend/app/ingestion/fetcher.py`: Safe `httpx` fetcher (timeouts, retry w/ backoff, per-source rate limiter, SSRF URL validator, descriptive `User-Agent`).
- `backend/app/ingestion/parser.py`: `feedparser` XML parser + resilient timestamp parser (RFC-2822, ISO-8601, naive-with-source-TZ, date-only).
- `backend/app/preprocessing/cleaner.py`: HTML tag stripping (BeautifulSoup), whitespace normalization, canonical URL normalization (strip tracking params like `utm_*`, force https when valid, remove fragments).
- `backend/app/preprocessing/dedup.py`: SHA-256 content hash (exact dup) + normalized-title / token-Jaccard near-duplicate check (Phase 1 baseline; semantic dedup arrives in Phase 2).
- `backend/app/database/session.py` & `models.py`: SQLAlchemy 2.x engine/session + Phase 1 schema.
- `backend/app/ingestion/pipeline.py`: Orchestrates one idempotent ingestion run, records `ingestion_runs`, updates source fetch status, emits structured summary report.
- `backend/app/cli.py`: Manual CLI (`ingest`, `sources`, `status`).

## 6. Technology Stack & Why Each Tool Is Required

| Layer | Choice | Why |
|---|---|---|
| Runtime | Python 3.11.15 (`uv`) | Preinstalled locally via `uv`; reliable wheels for ML stack |
| HTTP & RSS | `httpx`, `feedparser`, `beautifulsoup4` | Async-ready HTTP with timeouts/retries, battle-tested RSS/Atom parsing, clean HTML stripping |
| Validation & Config | `pydantic`, `pydantic-settings`, `PyYAML` | Strict runtime validation for configs, source registry, and API contracts |
| Storage | SQLAlchemy 2.x, Alembic, SQLite (MVP) → PostgreSQL (prod) | Authoritative relational store with idempotent constraints and portable migrations |
| ML (Phases 2–4) | `sentence-transformers`, `hdbscan`, `scikit-learn`, `spacy`, `transformers` (FinBERT) | Local reproducible embeddings, clustering, NER, and financial sentiment |
| Retrieval (Phases 5–10) | `qdrant-client`, `rank-bm25`, Cross-Encoder | Local embedded vector store (zero Docker in MVP) + lexical BM25 + RRF + reranking |
| LLM (Phase 5+) | `Ollama` default via provider-agnostic adapter | Zero API cost / private local inference; swap in OpenAI/Anthropic/Gemini via env |
| Backend API | `FastAPI`, `uvicorn` | Typed REST endpoints + OpenAPI docs |
| Frontend (Phase 19) | Next.js, React, TypeScript, Tailwind CSS, shadcn/ui | Professional terminal-grade dashboard (optional Streamlit quick-viewer earlier) |
| Testing | `pytest`, `pytest-cov`, `respx` | Deterministic offline unit & integration tests using isolated synthetic fixtures |

## 7. Phased Roadmap (Independently Usable Phases)

- **P0 — Essential MVP**
  - Phase 0: Architecture, planning, live source verification *(current)*
  - Phase 1: Authentic news ingestion, cleaning, dedup, SQLite persistence, CLI & tests
  - Phase 2 (core): Article embeddings & semantic dedup / story clustering baseline
  - Phase 3: Company/ticker/sector extraction & verified alias mapping
  - Phase 4: FinBERT sentiment (article-level + entity-aware)
  - Phase 5: Baseline RAG (Qdrant embedded + Ollama + strict citations + abstention)
  - Phase 6: ~50-question real-article evaluation benchmark (frozen dev/test splits)
  - Phase 18 (basic): Cited daily digest generator
  - Phase 19 (basic): Working read-only dashboard over real data
- **P1 — Professional Intelligence**
  - Phase 7: Chunking experiments
  - Phase 8: Embedding & vector index benchmarks
  - Phase 9: Hybrid retrieval (BM25 + dense + RRF + temporal/company filters)
  - Phase 10: Cross-encoder reranking, MMR & contextual compression
  - Phase 16 (core): Temporal evidence-backed knowledge graph
  - Phase 20: Security hardening & audit logging
  - Phase 21: Unified experiment registry & ablations
- **P2 — Advanced Research & Production**
  - Phases 11–15: Query understanding, conversation memory, structured router/text-to-SQL, self-correcting RAG, bounded LangGraph research workflows
  - Phase 17: Financial report & table PDF RAG
  - Phase 22: Docker Compose, PostgreSQL, Qdrant/Neo4j services, CI/CD, cloud deployment & monitoring

## 8. Prerequisites for Later Phases (No surprise mid-implementation asks)

- **Phases 1–4**: Zero external accounts, zero API keys, zero Docker. (Optional: real email in `SEC_USER_AGENT` env var for SEC fair-access compliance.)
- **Phase 5+**: Install **Ollama** locally (or provide `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `GEMINI_API_KEY`).
- **Phase 16 (optional server)** & **Phase 22**: Install **Docker** for PostgreSQL, Qdrant server, Neo4j, Redis.

## 9. Planned Repository Structure (Directories created only per phase)

```text
marketpulse/
├── config/
│   └── sources.yaml          # Created in Phase 0
├── backend/                  # Created in Phase 1
│   ├── app/
│   │   ├── core/
│   │   ├── database/
│   │   ├── ingestion/
│   │   ├── preprocessing/
│   │   └── cli.py
│   ├── migrations/
│   ├── tests/
│   └── pyproject.toml
├── frontend/                 # Created in Phase 19
├── data/                     # Gitignored runtime data (raw/processed/qdrant)
│   └── evaluation/           # Frozen benchmark JSONL (Phase 6, tracked if permitted)
├── experiments/              # Created in Phase 7/21
├── reports/                  # Created in Phase 18
└── docs/                     # ADRs if needed
```
