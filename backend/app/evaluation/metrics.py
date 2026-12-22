"""Standard IR evaluation metrics computed strictly on verified ground-truth IDs."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class QueryEvalResult:
    question_id: str
    question_type: str
    answerable: bool
    recall_at_k: float | None
    precision_at_k: float | None
    mrr: float | None
    ndcg_at_k: float | None
    retrieved_article_ids: list[str]
    latency_ms: float


def compute_retrieval_metrics(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    *,
    k: int = 5,
) -> tuple[float, float, float, float]:
    """Compute (Recall@k, Precision@k, MRR, nDCG@k) at article level (deduplicated ranks)."""
    dedup_retrieved: list[str] = []
    seen: set[str] = set()
    for aid in retrieved_ids:
        if aid not in seen:
            seen.add(aid)
            dedup_retrieved.append(aid)
        if len(dedup_retrieved) >= k:
            break

    rel_set = set(relevant_ids)
    if not rel_set:
        return 0.0, 0.0, 0.0, 0.0

    hits = [1 if aid in rel_set else 0 for aid in dedup_retrieved]
    recall = sum(hits) / len(rel_set)
    precision = sum(hits) / max(len(dedup_retrieved), 1)

    mrr = 0.0
    for rank, hit in enumerate(hits, start=1):
        if hit:
            mrr = 1.0 / rank
            break

    dcg = sum(h / math.log2(rank + 1) for rank, h in enumerate(hits, start=1))
    ideal_hits = min(len(rel_set), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    ndcg = (dcg / idcg) if idcg > 0 else 0.0

    return round(recall, 4), round(precision, 4), round(mrr, 4), round(ndcg, 4)


def aggregate_metrics(results: list[QueryEvalResult]) -> dict[str, object]:
    """Aggregate IR metrics across answerable queries plus latency percentiles."""
    answerable = [r for r in results if r.answerable and r.recall_at_k is not None]
    latencies = sorted(r.latency_ms for r in results)

    def _mean(vals: list[float]) -> float | None:
        return round(sum(vals) / len(vals), 4) if vals else None

    p50 = latencies[len(latencies) // 2] if latencies else None
    p95 = latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))] if latencies else None

    return {
        "total_questions": len(results),
        "answerable_questions": len(answerable),
        "unanswerable_questions": len(results) - len(answerable),
        "recall_at_k": _mean([r.recall_at_k for r in answerable if r.recall_at_k is not None]),
        "precision_at_k": _mean(
            [r.precision_at_k for r in answerable if r.precision_at_k is not None]
        ),
        "mrr": _mean([r.mrr for r in answerable if r.mrr is not None]),
        "ndcg_at_k": _mean([r.ndcg_at_k for r in answerable if r.ndcg_at_k is not None]),
        "latency_p50_ms": round(p50, 2) if p50 is not None else None,
        "latency_p95_ms": round(p95, 2) if p95 is not None else None,
    }
