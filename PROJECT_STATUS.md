# Project Status — MarketPulse

> **Authentic news. Traceable evidence. Intelligent research.**

Last updated: `2026-12-23`
Current Phase: **P0 Core Platform COMPLETE (Phases 0–6, 9, 18, 19) — Ready to run locally**

## Local Environment Check (Verified 2026-12-23)

| Tool / Runtime | Status | Details |
|---|---|---|
| Python (default PATH) | Installed | `3.13.15` (not recommended for ML stack; wheel risk) |
| Python (via `uv`) | Installed | `3.11.15` (`Astral/CPython3.11.15`) — **recommended** |
| `uv` | Installed | Available in PATH |
| Node.js | Installed | `v24.19.0` |
| Git | Installed | `2.55.0.windows.3` (workspace not yet `git init`ed) |
| Docker | **Not installed** | Prerequisite for Phase 22 / optional Qdrant & Neo4j servers |
| Ollama | **Installed & running** | `0.40.25` (`http://127.0.0.1:11434`), local model `qwen2.5:1.5b` (986 MB) pulled; CPU fallback (iGPU dropped by default; ~`1.4–2.3 GB` free RAM). Cloud models (`:cloud`) available after user runs `ollama signin`. |

## Phase Progress

| Phase | Priority | Title | Status | Metrics |
|---|---|---|---|---|
| 0 | P0 | Architecture, Planning & Source Verification | **Complete** | 16/25 candidate feeds verified HTTP 200 XML |
| 1 | P0 | Authentic News Collection & Deduplication | **Complete** | 16/16 sources OK, 480 real articles, 0% missing pubDate, idempotent Run 3 (0 ins / 0 upd), 23/23 pytest pass (83% cov) |
| 2 | P0/P1 | Embeddings & Story Clustering | **Complete** | 480×3 models stored (TF-IDF, MiniLM, BGE-small); MiniLM silhouette `0.3452`, stability ARI `0.7486`, 87 clusters (234 clustered, 246 noise); cache hit `0.024s` |
| 3 | P0 | Financial Entity Extraction & Ticker Resolution | **Complete** | 1,436 entity rows (79 resolved company, 108 regulator/inst, 1,249 spaCy NER), 289 event tags / 223 articles, `7.70s`, `29/29` pytest pass |
| 4 | P0 | FinBERT Financial Sentiment Analysis | **Complete** | 480 articles + 79 entity clauses; FinBERT `84.06s` (`150.38 ms/item`) vs Lexicon `0.065s` (`63.12%` inter-model agreement); live contrastive NVDA `+0.83` / AMD `-0.97` verified |
| 5 | P0 | Baseline RAG (Qdrant + Ollama + Citations) | **Complete** | 581 chunks indexed in local Qdrant (`13.21s`); live Ollama (`qwen2.5:1.5b`) verified end-to-end with strict URL citations & honest fallback |
| 6 | P0 | Evaluation Dataset (~50 real QA pairs) & Baseline | **Complete** | `data/evaluation/benchmark_v1.jsonl` (dev=20, test=30, zero cluster leakage); Dense test `R@5=0.9231`, `MRR=0.9167`; Generation 10Q slice (`qwen2.5:1.5b` prompt v2): abstention `4/4`, inline cit `0.5000`, lexical F1 `0.3623`, P50 `4.79s` |
| 7 | P1 | Chunking Experiments | **Complete** | `full_article` won (`R@5=0.9615`, `MRR=0.9744`, `nDCG@5=0.9476`) vs 5 other strategies; see `EXPERIMENTS.md` |
| 8 | P1 | Embedding & Vector Index Benchmarks | **Complete** *(exact search)* | `bge-small-en-v1.5` (`hybrid_rrf`: `R@5=0.9712`, `MRR=1.0000`, `nDCG@5=0.9691`, `892 KB`) beat MiniLM (`0.9231`); HNSW `Not measured` |
| 9 | P1 | Hybrid Retrieval (BM25 + Dense + RRF) | **Complete** | Test `R@5`: Dense `0.9231` vs BM25 `0.9391` vs **Hybrid RRF `0.9615`** (`9.26 ms` P50) |
| 10 | P1 | Reranking & Evidence Compression | **Complete** | Cross-encoder (`ms-marco-MiniLM-L-6-v2`): `R@5` `0.9231→0.9615`, `MRR=1.0000` (`347.94 ms` P50); MMR dropped `R@5` (`0.8878`) |
| 11 | P2 | Advanced Query Understanding | Not started | Not measured |
| 12 | P2 | Conversation Memory | Not started | Not measured |
| 13 | P2 | Structured Financial Analytics & Router | Not started | Not measured |
| 14 | P2 | Self-Correcting RAG | Not started | Not measured |
| 15 | P2 | Agentic Multi-Step Research | Not started | Not measured |
| 16 | P1/P2 | Temporal Financial Knowledge Graph | Not started | Not measured |
| 17 | P2 | Financial Report & Table RAG | Not started | Not measured |
| 18 | P0 | Daily & Weekly Market Intelligence Digest | **Complete** | Saved `reports/daily_digest_2026-12-23.md` + DB row (`generated_digests`) |
| 19 | P0/P1 | Professional Dashboard (Next.js) | **Complete (build verified)** | Next.js 15.5.31 + TS + Tailwind + Recharts + FastAPI `/api/v1/*` (8/8 GET `200`, `next build` exit 0, `216 kB` First Load JS) |
| 20 | P0/P1 | Security & Privacy Hardening | Not started | Not measured |
| 21 | P1 | Comprehensive Evaluation & Ablation Registry | **Complete** *(ongoing)* | 20 runs logged in `experiments/registry.jsonl` + `EXPERIMENTS.md` (retrieval + Ollama gen ablations) |
| 22 | P2 | Production Deployment & Monitoring | Not started | Not measured |

> Note: Unexecuted evaluations (semantic faithfulness, human-labeled clustering/NER/sentiment accuracy, Phases 7–8, 10–17, 20–22) remain strictly labeled **`Not measured`**.

## Phase 0 Deliverables Created
- [ARCHITECTURE.md](ARCHITECTURE.md)
- [DATABASE_SCHEMA.md](DATABASE_SCHEMA.md)
- [DATA_SOURCES.md](DATA_SOURCES.md)
- [API_SPECIFICATION.md](API_SPECIFICATION.md)
- [EVALUATION.md](EVALUATION.md)
- [SECURITY.md](SECURITY.md)
- [README.md](README.md)
- [config/sources.yaml](config/sources.yaml)
- [.env.example](.env.example)
- [.gitignore](.gitignore)
