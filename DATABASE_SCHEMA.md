# MarketPulse — Database Schema Specification

Authoritative store: **Relational Database** (`SQLite` for local Phases 1–4, `PostgreSQL` for Phase 5+/22 production).

## Portability & Integrity Rules
1. Use SQLAlchemy 2.x portable types (`String(36)` UUIDv4 IDs, `DateTime(timezone=True)` stored in **UTC**, `Text`, `JSON`).
2. Never substitute `fetched_at_utc` for a missing `published_at_utc`. Track raw timestamp string, timezone origin, and precision explicitly.
3. Keep raw/original publisher content strictly separate from AI-generated summaries, classifications, and sentiment.
4. Every ingestion write is **idempotent** (`canonical_url` unique check + `content_hash` comparison + `article_versions` history when content mutates).
5. Enforce foreign keys (`PRAGMA foreign_keys=ON` on SQLite connections).

---

## Phase 1 Core Tables (Implemented in Phase 1)

### `sources`
Mirrors `config/sources.yaml` with runtime health state.
- `source_id` (`VARCHAR(64)`, PK)
- `source_name` (`VARCHAR(255)`, NOT NULL)
- `source_type` (`VARCHAR(64)`, NOT NULL) — `official_regulator` | `official_government` | `stock_exchange` | `financial_media` | `wire_service`
- `authority_tier` (`VARCHAR(32)`, NOT NULL) — `primary` | `secondary_reporting`
- `feed_url` (`TEXT`, nullable)
- `website_url` (`TEXT`, NOT NULL)
- `region` (`VARCHAR(16)`, NOT NULL)
- `language` (`VARCHAR(8)`, NOT NULL, default `'en'`)
- `category` (`VARCHAR(64)`, NOT NULL)
- `access_method` (`VARCHAR(64)`, NOT NULL)
- `content_permissions` (`VARCHAR(64)`, NOT NULL)
- `allow_full_text_fetch` (`BOOLEAN`, NOT NULL, default `false`)
- `default_timezone` (`VARCHAR(64)`, NOT NULL, default `'UTC'`)
- `rate_limit_rps` (`FLOAT`, NOT NULL, default `0.5`)
- `authentication_required` (`BOOLEAN`, NOT NULL, default `false`)
- `enabled` (`BOOLEAN`, NOT NULL, default `false`)
- `verification_status` (`VARCHAR(64)`, NOT NULL)
- `reliability_notes` (`TEXT`, nullable)
- `last_successful_fetch` (`TIMESTAMPTZ`, nullable)
- `last_failed_fetch` (`TIMESTAMPTZ`, nullable)
- `last_error` (`TEXT`, nullable)
- `created_at_utc` (`TIMESTAMPTZ`, NOT NULL)
- `updated_at_utc` (`TIMESTAMPTZ`, NOT NULL)

### `ingestion_runs`
Audit trail for every scheduled or manual ingestion execution.
- `run_id` (`CHAR(36)`, PK)
- `started_at_utc` (`TIMESTAMPTZ`, NOT NULL)
- `finished_at_utc` (`TIMESTAMPTZ`, nullable)
- `trigger_type` (`VARCHAR(32)`, NOT NULL) — `cli` | `scheduled` | `api`
- `status` (`VARCHAR(32)`, NOT NULL) — `running` | `completed` | `partial_failure` | `failed`
- `sources_attempted` (`INT`, NOT NULL, default `0`)
- `sources_succeeded` (`INT`, NOT NULL, default `0`)
- `sources_failed` (`INT`, NOT NULL, default `0`)
- `items_seen` (`INT`, NOT NULL, default `0`)
- `articles_inserted` (`INT`, NOT NULL, default `0`)
- `articles_updated` (`INT`, NOT NULL, default `0`)
- `duplicates_skipped` (`INT`, NOT NULL, default `0`)
- `errors_json` (`JSON`, nullable)

### `articles`
Original authentic source records (immutable provenance + latest normalized snapshot).
- `article_id` (`CHAR(36)`, PK)
- `source_id` (`VARCHAR(64)`, FK → `sources.source_id`, NOT NULL, indexed)
- `external_guid` (`TEXT`, nullable) — RSS `<guid>` or `<id>`
- `title` (`TEXT`, NOT NULL) — cleaned original headline
- `title_normalized` (`TEXT`, NOT NULL, indexed) — lowercased, punctuation-stripped for near-dup detection
- `original_url` (`TEXT`, NOT NULL)
- `canonical_url` (`TEXT`, NOT NULL, **UNIQUE**, indexed)
- `author` (`TEXT`, nullable)
- `published_at_utc` (`TIMESTAMPTZ`, nullable, indexed)
- `published_at_raw` (`TEXT`, nullable) — verbatim timestamp string from source
- `published_timezone` (`VARCHAR(64)`, nullable) — parsed offset or source default
- `timestamp_tz_source` (`VARCHAR(32)`, NOT NULL) — `feed_explicit` | `source_default` | `missing`
- `timestamp_precision` (`VARCHAR(16)`, NOT NULL) — `datetime` | `date_only` | `missing`
- `fetched_at_utc` (`TIMESTAMPTZ`, NOT NULL, indexed)
- `updated_at_utc` (`TIMESTAMPTZ`, NOT NULL)
- `content` (`TEXT`, NOT NULL, default `''`) — cleaned text/excerpt permitted by license
- `content_hash` (`CHAR(64)`, NOT NULL, indexed) — SHA-256 of normalized `title + "\n" + content`
- `language` (`VARCHAR(16)`, NOT NULL, default `'en'`)
- `content_status` (`VARCHAR(32)`, NOT NULL) — `rss_excerpt_only` | `full_text_permitted` | `title_only` | `empty`
- `access_status` (`VARCHAR(32)`, NOT NULL) — `ok` | `paywalled` | `restricted` | `fetch_failed`
- `provenance` (`JSON`, NOT NULL) — `{feed_url, ingestion_run_id, extraction_method, original_content_type}`
- `license_metadata` (`JSON`, NOT NULL) — `{permissions, attribution_required, redistribution}`
- `is_duplicate_of` (`CHAR(36)`, FK → `articles.article_id`, nullable)
- `version_number` (`INT`, NOT NULL, default `1`)

Indexes: `(source_id, published_at_utc DESC)`, `(content_hash)`, `(title_normalized)`, `(fetched_at_utc DESC)`.

### `article_versions`
Preserves historical snapshots whenever an already-ingested `canonical_url` changes content hash.
- `version_id` (`CHAR(36)`, PK)
- `article_id` (`CHAR(36)`, FK → `articles.article_id`, NOT NULL, indexed)
- `version_number` (`INT`, NOT NULL)
- `title` (`TEXT`, NOT NULL)
- `content` (`TEXT`, NOT NULL)
- `content_hash` (`CHAR(64)`, NOT NULL)
- `recorded_at_utc` (`TIMESTAMPTZ`, NOT NULL)
- UNIQUE(`article_id`, `version_number`)

### `article_duplicates`
Logs exact and near-duplicate links for auditability & evaluation.
- `duplicate_id` (`CHAR(36)`, PK)
- `article_id` (`CHAR(36)`, FK → `articles.article_id`, nullable) — null when skipped pre-insert
- `canonical_article_id` (`CHAR(36)`, FK → `articles.article_id`, NOT NULL, indexed)
- `duplicate_url` (`TEXT`, NOT NULL)
- `match_type` (`VARCHAR(32)`, NOT NULL) — `canonical_url` | `content_hash` | `title_jaccard` | `semantic`
- `similarity_score` (`FLOAT`, NOT NULL)
- `detected_at_utc` (`TIMESTAMPTZ`, NOT NULL)

---

## Planned Tables (Created ONLY in their corresponding phase)

| Phase | Tables | Key Purpose |
|---|---|---|
| 2 | `embedding_metadata`, `story_clusters`, `cluster_articles` | Track embedding models/versions and time-constrained story grouping |
| 3 | `sectors`, `companies`, `company_aliases`, `tickers`, `article_entities` | Verified ticker/alias mapping with character-offset evidence spans |
| 4 | `sentiment_results` | Article-level & company-specific FinBERT scores + model version |
| 5 | `document_chunks`, `retrieval_logs`, `citations` | Chunk provenance linking Qdrant point IDs back to `article_id` |
| 6 & 21 | `evaluation_questions`, `evaluation_runs`, `experiment_results` | Frozen real-data benchmark + ablation registry |
| 16 | `financial_events`, `event_entities`, `relationships` | Temporal evidence-backed graph edges mirroring Neo4j |
| 18 | `generated_digests` | Daily/weekly cited reports, strictly separated from `articles` |
| 19–20 | `user_feedback`, `audit_logs` | Feedback loop and security/access audit trail |

> Do not create tables for future phases in Phase 1 migrations (Simplicity First).
