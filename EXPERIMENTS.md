# MarketPulse — Experiment Registry & Controlled Ablations (Phase 21)

> All metrics below are **real, measured outputs** executed on `2026-12-23` against the authentic
> 480-article SQLite corpus (`data/marketpulse.db`) and frozen `test` split
> (`data/evaluation/benchmark_v1.jsonl`, `30Q`: `26` answerable + `4` unanswerable, zero cluster
> leakage). Raw JSONL records: [experiments/registry.jsonl](experiments/registry.jsonl).
>
> **Hardware**: Windows 11, Intel Core Ultra 5 225H (14 cores), CPU inference, `15.50 GB` RAM.
> **Bias caveat**: `benchmark_v1.jsonl` was generated programmatically from headline keywords,
> which favors lexical overlap; human-paraphrased semantic QA remains required before locking
> final production defaults.

## Phase 7 — Chunking Ablations (`all-MiniLM-L6-v2`, `top_k=5`, frozen 30Q test)

| Experiment | Chunks | Mode | Recall@5 | MRR | nDCG@5 | Avg Tokens | Decision |
|---|---:|---|---:|---:|---:|---:|---|
| `P7-full_article-0-0` | 480 | dense | **0.9327** | 0.9167 | **0.9020** | 321.7 | **Retain (RSS corpus)** |
| `P7-full_article-0-0` | 480 | hybrid_rrf | **0.9615** | **0.9744** | **0.9476** | 330.4 | **Retain (RSS corpus)** |
| `P7-title_plus_fixed-600-100` | 581 | dense | 0.9231 | 0.9167 | 0.8945 | 337.9 | Baseline (previous MVP) |
| `P7-title_plus_fixed-600-100` | 581 | hybrid_rrf | 0.9231 | 0.9615 | 0.9267 | 342.4 | Superseded by `full_article` |
| `P7-title_plus_fixed-300-60` | 724 | hybrid_rrf | 0.9038 | 0.9615 | 0.9144 | 312.4 | Reject (over-splits RSS) |
| `P7-sentence-450-0` | 617 | hybrid_rrf | 0.9519 | **0.9744** | 0.9401 | 323.8 | Retain for long docs (Phase 17) |
| `P7-recursive-400-0` | 675 | hybrid_rrf | 0.8910 | 0.9615 | 0.9067 | 318.6 | Defer to long docs (Phase 17) |
| `P7-parent_child-320-0` | 731 | hybrid_rrf | 0.9006 | 0.9615 | 0.9125 | 604.6 | Defer (2× token cost on RSS) |

*Why `full_article` won:* `433/480` articles are short RSS excerpts and `47/480` are title-only.
Chunking them caused multiple fragments from the same article to crowd top-K.

## Phase 8 — Embedding Model Benchmark (`title_plus_fixed` 600/100, exact in-memory Qdrant)

| Experiment | Build (s) | Vector Bytes | Mode | Recall@5 | MRR | nDCG@5 | P50 (ms) | Decision |
|---|---:|---:|---|---:|---:|---:|---:|---|
| `P8-all-MiniLM-L6-v2` | 6.94 | 892,416 | dense | 0.9231 | 0.9167 | 0.8945 | 13.71 | Baseline |
| `P8-all-MiniLM-L6-v2` | 6.94 | 892,416 | hybrid_rrf | 0.9231 | 0.9615 | 0.9267 | 14.48 | Superseded |
| `P8-bge-small-en-v1.5` | 13.97 | 892,416 | dense | **0.9615** | **0.9615** | **0.9454** | 18.65 | **Retain candidate** |
| `P8-bge-small-en-v1.5` | 13.97 | 892,416 | hybrid_rrf | **0.9712** | **1.0000** | **0.9691** | 19.40 | **Retain (best retrieval)** |

*Key insight:* `BAAI/bge-small-en-v1.5` uses the **exact same 384-d footprint** as MiniLM and
showed worse anisotropy for fixed-threshold Phase 2 clustering (`0.88`), yet **decisively outperforms
MiniLM in retrieval ranking** (`+4.81 pts` Recall@5, `1.0000` MRR).
*Index note:* Local embedded Qdrant performs exact cosine search; HNSW/quantization benchmarks
require a server Qdrant deployment (Docker, Phase 22) and remain **`Not measured`**.

## Phase 10 — Reranking & Compression (`all-MiniLM-L6-v2` 600/100, `candidate_k=20 → top_k=5`)

| Experiment | Recall@5 | MRR | nDCG@5 | Source Div | Avg Tokens | P50 (ms) | Decision |
|---|---:|---:|---:|---:|---:|---:|---|
| `P10-hybrid_rrf_baseline` | 0.9231 | 0.9615 | 0.9267 | 0.6067 | 342.4 | 13.19 | Baseline |
| `P10-hybrid_rrf_mmr_0.7` | 0.8878 | 0.9231 | 0.8711 | **0.6133** | 333.6 | 13.20 | Reject as default (drops R@5) |
| `P10-hybrid_rrf_cross_encoder` | **0.9615** | **1.0000** | **0.9654** | 0.5533 | 339.8 | 347.94 | **Retain (high precision)** |
| `P10-hybrid_rrf_ce_compressed_360` | **0.9615** | **1.0000** | **0.9654** | 0.5533 | **299.8** | 448.96 | Optional for long docs |

*Model:* `cross-encoder/ms-marco-MiniLM-L-6-v2` (CPU). Adds ~`335 ms` over RRF, negligible
compared to local LLM generation latency (`~4.8 s` P50).

*Reproducibility caveat:* Phase 9's earlier persisted `data/qdrant` run used `candidate_k=25`
(`R@5=0.9615` for MiniLM 600/100), whereas this isolated script fixed `candidate_k=20` across all
ablations (`R@5=0.9231`), showing sensitivity to candidate pool size on small corpora.

## Phase 5–6 — Live Generation Ablation (`qwen2.5:1.5b` local Ollama CPU, 10Q frozen test slice)

| Version | Report | OK | Abstain (unans) | False Abstain (ans) | Inline Cite (ans) | Lexical F1* | P50 (ms) | Comp Tok | Decision |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Prompt v1 | [eval_gen_qwen2.5_1.5b_baseline.json](experiments/eval_gen_qwen2.5_1.5b_baseline.json) | 10/10 | 1.0000 (4/4) | **0.1667** (1/6) | 0.0000 (0/5) | 0.3041 | 6,965.86 | 1,216 | Superseded |
| Prompt v2 | [eval_gen_qwen2.5_1.5b_prompt_v2.json](experiments/eval_gen_qwen2.5_1.5b_prompt_v2.json) | 10/10 | 1.0000 (4/4) | 0.3333 (2/6) | **0.5000** (2/4) | **0.3623** | **4,787.06** | **484** | Retain (needs stronger LLM) |

*\*Lexical token F1 is a heuristic against `expected_answer`; semantic faithfulness remains **`Not measured`**.*
