"""Clustering evaluation helpers: cross-model ARI and subsample stability."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import adjusted_rand_score

from app.clustering.engine import cluster_articles_hdbscan
from app.database.models import Article


def compare_labelings_ari(labels_a: np.ndarray, labels_b: np.ndarray) -> float:
    """Compute Adjusted Rand Index between two label arrays (noise=-1 included)."""
    if len(labels_a) != len(labels_b) or len(labels_a) < 2:
        return 0.0
    return round(float(adjusted_rand_score(labels_a, labels_b)), 4)


def measure_subsample_stability(
    articles: list[Article],
    vectors: np.ndarray,
    *,
    model_name: str,
    full_labels: np.ndarray,
    min_cluster_size: int = 2,
    min_samples: int = 2,
    max_window_days: float = 7.0,
    n_trials: int = 5,
    fraction: float = 0.8,
    seed: int = 42,
) -> float | None:
    """Measure clustering stability via mean ARI across random subsamples."""
    n = len(articles)
    if n < 10 or len(full_labels) != n:
        return None
    rng = np.random.default_rng(seed)
    sample_size = max(min_cluster_size * 2, int(n * fraction))
    scores: list[float] = []
    for _ in range(n_trials):
        idx = np.sort(rng.choice(n, size=sample_size, replace=False))
        sub_articles = [articles[int(i)] for i in idx]
        sub_vecs = vectors[idx]
        sub_res, _ = cluster_articles_hdbscan(
            sub_articles,
            sub_vecs,
            model_name=model_name,
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            max_window_days=max_window_days,
        )
        scores.append(float(adjusted_rand_score(full_labels[idx], sub_res.labels)))
    return round(float(np.mean(scores)), 4)
