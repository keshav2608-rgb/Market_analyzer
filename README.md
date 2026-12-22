# MarketPulse — Financial News Intelligence & Advanced RAG Platform

> **Authentic news. Traceable evidence. Intelligent research.**

MarketPulse is a production-oriented financial news intelligence platform built in gated phases. Every production record originates from verified, publicly accessible RSS feeds or official regulatory releases—with full source provenance, strict separation between publisher content and AI outputs, and verifiable URL citations.

## Current Status
- **P0 Core Platform (Phases 0–6, 9, 18, 19)**: **Complete & Verified** (`480` authentic articles from `16/16` live feeds, `87` time-windowed clusters, `1,436` entity rows, FinBERT article + entity-aware sentiment, local Qdrant + BM25 + Hybrid RRF retrieval, `50`-Q real benchmark, cited daily digest, FastAPI `/api/v1/*`, Next.js 15 dashboard).
- **LLM Generation**: Ollama is not installed on this machine; `/api/v1/ask` and `marketpulse ask` return verified retrieved evidence only and refuse to fabricate answers until Ollama (or an API key in `.env`) is configured.
- See [PROJECT_STATUS.md](PROJECT_STATUS.md) and [EVALUATION.md](EVALUATION.md) for exact measured metrics (`Not measured` where unexecuted).

## Quickstart (Windows PowerShell)
```powershell
# Backend pipeline (already populated in data/marketpulse.db & data/qdrant)
cd backend
uv run alembic upgrade head
uv run marketpulse ingest
uv run marketpulse embed --backend st --model sentence-transformers/all-MiniLM-L6-v2
uv run marketpulse cluster --model sentence-transformers/all-MiniLM-L6-v2 --persist
uv run marketpulse extract-entities
uv run marketpulse analyze-sentiment --backend finbert --compare-model lexicon-baseline-v1
uv run marketpulse index-rag
uv run marketpulse digest --save --out ../reports/daily_digest_latest.md

# Start FastAPI backend (port 8000)
uv run uvicorn app.api.main:app --host 127.0.0.1 --port 8000

# In a second terminal — start Next.js dashboard (port 3000)
cd frontend
npm run dev
```

## Non-Negotiable Principles
1. **Zero fabricated data**: No synthetic news, invented URLs, fake metrics, or hardcoded dashboard stats.
2. **Traceable provenance**: Original article text/excerpts and timestamps are stored separately from AI summaries, sentiment, and entities.
3. **Strict abstention**: When evidence is insufficient, return `"Not found in the available articles."`
4. **Respect access & copyright**: No paywall bypasses, no WAF evasion, `robots.txt` respected.

## Documentation Map
- [ARCHITECTURE.md](ARCHITECTURE.md) — System design, data flow, risks, module interfaces & roadmap
- [DATA_SOURCES.md](DATA_SOURCES.md) — Live HTTP verification results for 25+ candidate feeds
- [DATABASE_SCHEMA.md](DATABASE_SCHEMA.md) — Authoritative relational schema & portability rules
- [API_SPECIFICATION.md](API_SPECIFICATION.md) — REST API & citation contracts
- [EVALUATION.md](EVALUATION.md) — Ground-truth benchmark rules & metrics (`Not measured` until run)
- [SECURITY.md](SECURITY.md) — SSRF, prompt injection, secrets & compliance controls
- [config/sources.yaml](config/sources.yaml) — Configurable verified source registry

## Recommended Local Runtime
- Python `3.11.15` (via `uv`), Node `v24+` (for Phase 19 frontend)
- Zero external API keys or Docker required for Phases 1–4.
