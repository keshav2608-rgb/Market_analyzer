"""Semantic duplicate & related-coverage detection with time-window distinction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.database.models import Article


@dataclass(frozen=True)
class SemanticPair:
    """High-similarity article pair labeled conservatively (not assumed same event)."""

    article_id_a: str
    article_id_b: str
    source_id_a: str
    source_id_b: str
    title_a: str
    title_b: str
    cosine_similarity: float
    hours_apart: float | None
    category: str  # semantic_syndicated_candidate | related_event_candidate


def _hours_between(a: Article, b: Article) -> float | None:
    if a.published_at_utc is None or b.published_at_utc is None:
        return None
    delta = abs((a.published_at_utc - b.published_at_utc).total_seconds()) / 3600.0
    return round(delta, 2)


def find_semantic_pairs(
    articles: list[Article],
    vectors: np.ndarray,
    *,
    syndicated_threshold: float = 0.88,
    related_threshold: float = 0.72,
    syndicated_max_hours: float = 72.0,
    related_max_hours: float = 168.0,
    max_results: int = 100,
) -> list[SemanticPair]:
    """Identify high-cosine pairs within time windows, distinguishing syndicated vs related."""
    n = len(articles)
    if n < 2 or vectors.shape[0] != n:
        return []

    sim_matrix = vectors @ vectors.T
    pairs: list[SemanticPair] = []
    for i in range(n):
        for j in range(i + 1, n):
            score = float(sim_matrix[i, j])
            if score < related_threshold:
                continue
            art_a, art_b = articles[i], articles[j]
            hours = _hours_between(art_a, art_b)

            if score >= syndicated_threshold and (hours is None or hours <= syndicated_max_hours):
                category = "semantic_syndicated_candidate"
            elif hours is None or hours <= related_max_hours:
                category = "related_event_candidate"
            else:
                # High similarity far apart in time is often a recurring template or same-company
                # unrelated event — exclude from short-window duplicate/related candidates.
                continue

            pairs.append(
                SemanticPair(
                    article_id_a=art_a.article_id,
                    article_id_b=art_b.article_id,
                    source_id_a=art_a.source_id,
                    source_id_b=art_b.source_id,
                    title_a=art_a.title,
                    title_b=art_b.title,
                    cosine_similarity=round(score, 4),
                    hours_apart=hours,
                    category=category,
                )
            )

    pairs.sort(key=lambda p: p.cosine_similarity, reverse=True)
    return pairs[:max_results]
