"""Time-windowed HDBSCAN story clustering over L2-normalized article vectors."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

import numpy as np
from sklearn.cluster import HDBSCAN
from sqlalchemy.orm import Session

from app.database.models import Article, ClusterArticle, StoryCluster, new_uuid, utc_now


@dataclass(frozen=True)
class ClusteringResult:
    run_id: str
    model_name: str
    algorithm: str
    labels: np.ndarray  # length N, -1 = noise
    n_clusters: int
    n_clustered: int
    n_noise: int
    silhouette_cosine: float | None
    mean_intra_cosine: float | None
    max_span_hours: float | None


def _split_by_time_window(
    indices: list[int],
    articles: list[Article],
    *,
    max_window_days: float,
    min_cluster_size: int,
) -> list[list[int]]:
    """Split a raw cluster chronologically so unrelated events weeks apart do not merge."""
    if len(indices) < min_cluster_size:
        return []

    dated = [i for i in indices if articles[i].published_at_utc is not None]
    undated = [i for i in indices if articles[i].published_at_utc is None]
    if not dated:
        return [indices]

    dated.sort(key=lambda i: articles[i].published_at_utc)  # type: ignore[arg-type, return-value]
    max_delta = timedelta(days=max_window_days)

    groups: list[list[int]] = []
    current = [dated[0]]
    anchor = articles[dated[0]].published_at_utc
    assert anchor is not None
    for idx in dated[1:]:
        ts = articles[idx].published_at_utc
        assert ts is not None
        if ts - anchor <= max_delta:
            current.append(idx)
        else:
            if len(current) >= min_cluster_size:
                groups.append(current)
            current = [idx]
            anchor = ts
    if len(current) >= min_cluster_size:
        groups.append(current)

    # Keep undated articles only when exactly one valid group exists; otherwise treat as noise.
    if undated:
        if len(groups) == 1:
            groups[0].extend(undated)
        elif len(undated) >= min_cluster_size:
            groups.append(undated)
    return groups


def _compute_cluster_stats(
    vecs: np.ndarray,
) -> tuple[np.ndarray, int, float, np.ndarray]:
    centroid = vecs.mean(axis=0)
    norm = float(np.linalg.norm(centroid))
    if norm > 0.0:
        centroid = centroid / norm
    sims = vecs @ centroid
    rep_local_idx = int(np.argmax(sims))
    if len(vecs) >= 2:
        pair_mat = vecs @ vecs.T
        tri_u = pair_mat[np.triu_indices(len(vecs), k=1)]
        mean_cos = float(tri_u.mean())
    else:
        mean_cos = 1.0
    return centroid, rep_local_idx, mean_cos, sims


def cluster_articles_hdbscan(
    articles: list[Article],
    vectors: np.ndarray,
    *,
    model_name: str,
    min_cluster_size: int = 2,
    min_samples: int = 2,
    max_window_days: float = 7.0,
    cluster_selection_epsilon: float = 0.0,
) -> tuple[ClusteringResult, list[tuple[list[int], np.ndarray | None, int, float, np.ndarray]]]:
    """Run sklearn HDBSCAN on normalized vectors and enforce chronological max_window_days.

    Note: For L2-normalized vectors, Euclidean distance sqrt(2 - 2*cos) is strictly
    monotonic with cosine distance, so Euclidean HDBSCAN preserves cosine neighborhood order.
    """
    from sklearn.metrics import silhouette_score

    n = len(articles)
    run_id = new_uuid()
    labels_out = np.full(n, -1, dtype=int)
    if n < min_cluster_size:
        return (
            ClusteringResult(
                run_id=run_id,
                model_name=model_name,
                algorithm="sklearn-HDBSCAN-time-windowed",
                labels=labels_out,
                n_clusters=0,
                n_clustered=0,
                n_noise=n,
                silhouette_cosine=None,
                mean_intra_cosine=None,
                max_span_hours=None,
            ),
            [],
        )

    model = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="euclidean",
        cluster_selection_epsilon=cluster_selection_epsilon,
        copy=True,
    )
    raw_labels = model.fit_predict(vectors)
    raw_probs = getattr(model, "probabilities_", None)

    by_label: dict[int, list[int]] = {}
    for idx, lbl in enumerate(raw_labels):
        if lbl >= 0:
            by_label.setdefault(int(lbl), []).append(idx)

    final_groups: list[tuple[list[int], np.ndarray | None, int, float, np.ndarray]] = []
    next_label = 0
    intra_means: list[float] = []
    spans: list[float] = []

    for raw_indices in by_label.values():
        subgroups = _split_by_time_window(
            raw_indices,
            articles,
            max_window_days=max_window_days,
            min_cluster_size=min_cluster_size,
        )
        for group_indices in subgroups:
            for idx in group_indices:
                labels_out[idx] = next_label
            sub_vecs = vectors[group_indices]
            _centroid, rep_local, mean_cos, sims = _compute_cluster_stats(sub_vecs)
            sub_probs = (
                np.asarray([float(raw_probs[i]) for i in group_indices], dtype=np.float32)
                if raw_probs is not None
                else None
            )
            final_groups.append((group_indices, sub_probs, rep_local, mean_cos, sims))
            intra_means.append(mean_cos)

            pub_times = [
                articles[i].published_at_utc
                for i in group_indices
                if articles[i].published_at_utc is not None
            ]
            if len(pub_times) >= 2:
                span_h = (max(pub_times) - min(pub_times)).total_seconds() / 3600.0
                spans.append(span_h)
            next_label += 1

    clustered_mask = labels_out >= 0
    n_clustered = int(clustered_mask.sum())
    n_noise = n - n_clustered
    sil: float | None = None
    if next_label >= 2 and n_clustered > next_label:
        raw_sil = silhouette_score(
            vectors[clustered_mask], labels_out[clustered_mask], metric="cosine"
        )
        sil = round(float(raw_sil), 4)

    result = ClusteringResult(
        run_id=run_id,
        model_name=model_name,
        algorithm="sklearn-HDBSCAN-time-windowed",
        labels=labels_out,
        n_clusters=next_label,
        n_clustered=n_clustered,
        n_noise=n_noise,
        silhouette_cosine=sil,
        mean_intra_cosine=round(float(np.mean(intra_means)), 4) if intra_means else None,
        max_span_hours=round(float(max(spans)), 2) if spans else None,
    )
    return result, final_groups


def persist_clusters(
    session: Session,
    articles: list[Article],
    result: ClusteringResult,
    groups: list[tuple[list[int], np.ndarray | None, int, float, np.ndarray]],
    params: dict[str, object],
) -> None:
    """Persist derived StoryCluster and ClusterArticle rows for one clustering run."""
    now = utc_now()
    for label_idx, (group_indices, probs, rep_local, mean_cos, sims) in enumerate(groups):
        member_articles = [articles[i] for i in group_indices]
        rep_article = member_articles[rep_local]
        pub_times = [a.published_at_utc for a in member_articles if a.published_at_utc is not None]
        source_ids = {a.source_id for a in member_articles}

        cluster = StoryCluster(
            clustering_run_id=result.run_id,
            cluster_label=label_idx,
            model_name=result.model_name,
            algorithm=result.algorithm,
            representative_article_id=rep_article.article_id,
            representative_title=rep_article.title,
            article_count=len(member_articles),
            source_count=len(source_ids),
            earliest_published_utc=min(pub_times) if pub_times else None,
            latest_published_utc=max(pub_times) if pub_times else None,
            mean_cosine_similarity=round(mean_cos, 4),
            params_json=params,
            created_at_utc=now,
        )
        session.add(cluster)
        session.flush()

        for local_pos, art in enumerate(member_articles):
            prob = float(probs[local_pos]) if probs is not None else None
            session.add(
                ClusterArticle(
                    cluster_id=cluster.cluster_id,
                    article_id=art.article_id,
                    similarity_to_centroid=round(float(sims[local_pos]), 4),
                    membership_probability=round(prob, 4) if prob is not None else None,
                    is_representative=(local_pos == rep_local),
                )
            )
    session.commit()
