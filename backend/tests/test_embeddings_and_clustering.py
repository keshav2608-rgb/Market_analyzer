"""Offline unit & integration tests for Phase 2 embeddings and story clustering.

Uses deterministic synthetic vectors/articles inside temporary SQLite databases only.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
from sqlalchemy import select

from app.clustering.duplicates import find_semantic_pairs
from app.clustering.engine import cluster_articles_hdbscan, persist_clusters
from app.clustering.evaluation import compare_labelings_ari
from app.database.models import Article, ClusterArticle, Source, StoryCluster
from app.database.session import create_db_engine, create_session_factory, init_db
from app.embeddings.encoder import TfidfBaselineEncoder
from app.embeddings.store import embed_articles_incremental, load_article_embeddings
from tests.conftest import make_test_settings


class _DeterministicFakeEncoder:
    model_name = "fake-unit-test-4d"

    def encode(self, texts: list[str], *, batch_size: int = 32) -> np.ndarray:
        vecs = []
        for t in texts:
            low = t.lower()
            if "rate" in low or "central bank" in low:
                v = np.array([1.0, 0.02, 0.0, 0.0], dtype=np.float32)
            elif "chip" in low or "semiconductor" in low:
                v = np.array([0.0, 1.0, 0.02, 0.0], dtype=np.float32)
            else:
                v = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
            vecs.append(v / np.linalg.norm(v))
        return np.vstack(vecs).astype(np.float32)


def _seed_articles(session) -> list[Article]:
    now = datetime(2026, 12, 22, 12, 0, tzinfo=UTC)
    session.add(
        Source(
            source_id="s1",
            source_name="Test Source 1",
            source_type="financial_media",
            authority_tier="secondary_reporting",
            website_url="https://s1.example.test",
            region="US",
            category="markets",
            access_method="rss",
            content_permissions="rss_metadata_and_excerpt",
            enabled=True,
            verification_status="test",
        )
    )
    rows = [
        Article(
            article_id="a1",
            source_id="s1",
            title="Central bank holds policy rate steady",
            title_normalized="central bank holds policy rate steady",
            original_url="https://s1.example.test/1",
            canonical_url="https://s1.example.test/1",
            published_at_utc=now,
            content="Monetary policy statement unchanged.",
            content_hash="h1",
            content_status="rss_excerpt_only",
            provenance={},
            license_metadata={},
        ),
        Article(
            article_id="a2",
            source_id="s1",
            title="Central bank leaves key interest rate unchanged",
            title_normalized="central bank leaves key interest rate unchanged",
            original_url="https://s1.example.test/2",
            canonical_url="https://s1.example.test/2",
            published_at_utc=now + timedelta(hours=3),
            content="Policy rate review kept steady.",
            content_hash="h2",
            content_status="rss_excerpt_only",
            provenance={},
            license_metadata={},
        ),
        # Same topic, 25 days later -> must NOT merge with a1/a2 when max_window_days=7!
        Article(
            article_id="a3",
            source_id="s1",
            title="Central bank rate commentary next month",
            title_normalized="central bank rate commentary next month",
            original_url="https://s1.example.test/3",
            canonical_url="https://s1.example.test/3",
            published_at_utc=now + timedelta(days=25),
            content="Later policy rate meeting preview.",
            content_hash="h3",
            content_status="rss_excerpt_only",
            provenance={},
            license_metadata={},
        ),
        Article(
            article_id="a4",
            source_id="s1",
            title="Global semiconductor chip demand surges",
            title_normalized="global semiconductor chip demand surges",
            original_url="https://s1.example.test/4",
            canonical_url="https://s1.example.test/4",
            published_at_utc=now + timedelta(hours=1),
            content="Chip foundry utilization climbs.",
            content_hash="h4",
            content_status="rss_excerpt_only",
            provenance={},
            license_metadata={},
        ),
        Article(
            article_id="a5",
            source_id="s1",
            title="Semiconductor chip makers expand capacity",
            title_normalized="semiconductor chip makers expand capacity",
            original_url="https://s1.example.test/5",
            canonical_url="https://s1.example.test/5",
            published_at_utc=now + timedelta(hours=5),
            content="New chip wafer lines announced.",
            content_hash="h5",
            content_status="rss_excerpt_only",
            provenance={},
            license_metadata={},
        ),
    ]
    session.add_all(rows)
    session.commit()
    return rows


def test_incremental_embedding_and_time_windowed_clustering(tmp_path: Path) -> None:
    settings = make_test_settings(tmp_path)
    engine = create_db_engine(settings.database_url)
    init_db(engine)
    session_factory = create_session_factory(engine)
    encoder = _DeterministicFakeEncoder()

    with session_factory() as session:
        _seed_articles(session)

        s1 = embed_articles_incremental(session, encoder)
        assert s1.total_articles == 5
        assert s1.embedded_new == 5
        assert s1.skipped_cached == 0
        assert s1.dimension == 4

        # Second pass skips all cached vectors
        s2 = embed_articles_incremental(session, encoder)
        assert s2.embedded_new == 0
        assert s2.skipped_cached == 5

        articles, vecs = load_article_embeddings(session, encoder.model_name)
        assert len(articles) == 5
        assert vecs.shape == (5, 4)

        # Pairwise semantic duplicates exclude a3 (25 days later) from syndicated/related window
        pairs = find_semantic_pairs(
            articles, vecs, syndicated_threshold=0.95, related_max_hours=168
        )
        pair_ids = {(p.article_id_a, p.article_id_b) for p in pairs}
        assert ("a1", "a2") in pair_ids
        assert ("a1", "a3") not in pair_ids

        # Time-windowed HDBSCAN yields 2 valid clusters: {a1, a2} and {a4, a5}; a3 is noise (-1)
        result, groups = cluster_articles_hdbscan(
            articles,
            vecs,
            model_name=encoder.model_name,
            min_cluster_size=2,
            min_samples=2,
            max_window_days=7.0,
        )
        assert result.n_clusters == 2
        assert result.n_clustered == 4
        assert result.n_noise == 1
        assert result.silhouette_cosine is not None and result.silhouette_cosine > 0.9

        persist_clusters(session, articles, result, groups, {"max_window_days": 7.0})
        assert len(session.execute(select(StoryCluster)).scalars().all()) == 2
        assert len(session.execute(select(ClusterArticle)).scalars().all()) == 4

    engine.dispose()


def test_tfidf_baseline_and_ari_helper() -> None:
    enc = TfidfBaselineEncoder(max_features=100)
    vecs = enc.encode(
        [
            "Federal Reserve cuts benchmark interest rate by 25 bps",
            "Benchmark interest rate cut announced by Federal Reserve",
            "Indian software exporter wins banking cloud contract",
        ]
    )
    assert vecs.shape[0] == 3
    norms = np.linalg.norm(vecs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    assert float(vecs[0] @ vecs[1]) > float(vecs[0] @ vecs[2])
    assert compare_labelings_ari(np.array([0, 0, 1]), np.array([1, 1, 0])) == 1.0
