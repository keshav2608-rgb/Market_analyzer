# MarketPulse — API Specification (Contract Draft)

> REST API implemented via FastAPI starting in later MVP phase (not Phase 1, which delivers the ingestion engine + CLI first). Base prefix: `/api/v1`.

## Standard Error Format
```json
{
  "error": {
    "code": "SOURCE_UNAVAILABLE",
    "message": "Human-readable description without secrets or stack traces",
    "request_id": "uuid"
  }
}
```

## Standard Citation Object (Used by RAG, Digests & Graph)
```json
{
  "citation_index": 1,
  "article_id": "uuid",
  "title": "Original headline verbatim",
  "publisher": "Source name",
  "authority_tier": "primary | secondary_reporting",
  "published_at_utc": "2026-12-22T18:25:04Z | null",
  "timestamp_precision": "datetime | date_only | missing",
  "original_url": "https://...",
  "content_status": "rss_excerpt_only | full_text_permitted",
  "evidence_excerpt": "Verbatim quote supporting the claim"
}
```

## Planned Endpoints

### Health & System (P0)
- `GET /api/v1/health` — Liveness probe (`status`, `db_ok`, `timestamp_utc`).
- `GET /api/v1/health/sources` — Source registry health, `last_successful_fetch`, `last_failed_fetch`, error summary.
- `GET /api/v1/ingestion/runs` — Paginated history of `ingestion_runs`.
- `POST /api/v1/ingestion/run` — Trigger bounded manual ingestion run (protected by API key in Phase 20).

### Articles & News Explorer (P0)
- `GET /api/v1/articles` — Filters: `q`, `source_id`, `region`, `authority_tier`, `company`, `sector`, `date_from`, `date_to`, `content_status`, `page`, `page_size`.
- `GET /api/v1/articles/{article_id}` — Full provenance record, versions, duplicate links, entities, sentiment.

### Intelligence & Analytics (P0–P1)
- `GET /api/v1/clusters` — Story clusters within time window (Phase 2).
- `GET /api/v1/companies/{ticker}` — Profile, recent articles, sentiment timeline (Phases 3–4).
- `GET /api/v1/sectors/{sector}/summary` — Sector news and sentiment aggregation (Phases 3–4).
- `GET /api/v1/digests` — Daily/weekly cited market digests (Phase 18).

### Grounded RAG & Research (P0–P2)
- `POST /api/v1/ask` — Request: `{question, filters: {date_from, date_to, companies, sources}, session_id?}`. Response: `{answer, abstained: bool, citations: [...], retrieval_trace, latency_ms}`. When evidence is insufficient, `abstained=true` and `answer="Not found in the available articles."`.
- `GET /api/v1/graph/entity/{entity_id}` — Subgraph with evidence-linked temporal edges (Phase 16).

### Evaluation (P1)
- `GET /api/v1/evaluation/experiments` — Experiment registry and verified comparison tables (never fabricated metrics).
