"""Reciprocal Rank Fusion (RRF) and weighted fusion for hybrid BM25 + dense retrieval."""

from __future__ import annotations

from collections import defaultdict


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    *,
    rrf_k: int = 60,
    top_n: int = 10,
) -> list[tuple[str, float]]:
    """Fuse multiple ranked item-ID lists via RRF: sum(1 / (rrf_k + rank))."""
    scores: dict[str, float] = defaultdict(float)
    for ranking in ranked_lists:
        seen: set[str] = set()
        rank = 0
        for item_id in ranking:
            if item_id in seen:
                continue
            seen.add(item_id)
            rank += 1
            scores[item_id] += 1.0 / (rrf_k + rank)

    fused = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return [(item_id, round(score, 6)) for item_id, score in fused[:top_n]]
