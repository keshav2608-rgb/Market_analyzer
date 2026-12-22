"""Integration tests for full idempotent ingestion, dedup, versioning, and error isolation."""

from __future__ import annotations

from pathlib import Path

import httpx
import respx
from sqlalchemy import select

from app.database.models import Article, ArticleDuplicate, ArticleVersion, IngestionRun, Source
from app.database.session import create_db_engine, create_session_factory, init_db
from app.ingestion.fetcher import SafeFeedFetcher
from app.ingestion.pipeline import run_ingestion
from tests.conftest import (
    SAMPLE_RSS_MEDIA_WITH_DUPS,
    SAMPLE_RSS_PRIMARY,
    SAMPLE_RSS_PRIMARY_UPDATED,
    make_test_registry,
    make_test_settings,
)


def test_pipeline_ingest_idempotency_dedup_and_versioning(tmp_path: Path) -> None:
    settings = make_test_settings(tmp_path)
    registry = make_test_registry()
    engine = create_db_engine(settings.database_url)
    init_db(engine)
    session_factory = create_session_factory(engine)

    with respx.mock() as mock:
        mock.get("https://regulator.example.test/feed.xml").mock(
            return_value=httpx.Response(
                200, content=SAMPLE_RSS_PRIMARY, headers={"content-type": "application/xml"}
            )
        )
        mock.get("https://publisher.example.test/rss.xml").mock(
            return_value=httpx.Response(
                200,
                content=SAMPLE_RSS_MEDIA_WITH_DUPS,
                headers={"content-type": "application/xml"},
            )
        )

        with (
            session_factory() as session,
            SafeFeedFetcher(resolve_dns=False, max_retries=0, backoff_base_seconds=0.0) as fetcher,
        ):
            # Run 1: inserts 2 primary + 1 unique media (1 near-dup skipped, 1 bad scheme skipped)
            r1 = run_ingestion(session, registry, settings, fetcher)
            assert r1.status == "completed"
            assert r1.sources_attempted == 2  # disabled source excluded
            assert r1.articles_inserted == 3
            assert r1.duplicates_skipped == 1

            articles = session.execute(select(Article)).scalars().all()
            assert len(articles) == 3
            dups = session.execute(select(ArticleDuplicate)).scalars().all()
            assert len(dups) == 1
            assert dups[0].match_type == "title_jaccard"

            # Verify canonical URL stripped tracking params and HTML stripped scripts
            reg101 = session.execute(
                select(Article).where(Article.external_guid == "reg-101")
            ).scalar_one()
            assert reg101.canonical_url == "https://regulator.example.test/release/101"
            assert "script" not in reg101.content.lower()
            assert reg101.timestamp_tz_source == "source_default"
            assert reg101.published_timezone == "Asia/Kolkata"

            # Verify title-only content status
            semi = session.execute(
                select(Article).where(Article.canonical_url.contains("/articles/201"))
            ).scalar_one()
            assert semi.content_status == "title_only"

            # Run 2 (exact same feeds): must be strictly idempotent (0 inserts, 0 updates)
            r2 = run_ingestion(session, registry, settings, fetcher)
            assert r2.articles_inserted == 0
            assert r2.articles_updated == 0
            assert len(session.execute(select(Article)).scalars().all()) == 3

        # Run 3: primary item 101 content changed -> preserves snapshot in article_versions
        mock.get("https://regulator.example.test/feed.xml").mock(
            return_value=httpx.Response(
                200,
                content=SAMPLE_RSS_PRIMARY_UPDATED,
                headers={"content-type": "application/xml"},
            )
        )
        with (
            session_factory() as session,
            SafeFeedFetcher(resolve_dns=False, max_retries=0, backoff_base_seconds=0.0) as fetcher,
        ):
            r3 = run_ingestion(session, registry, settings, fetcher)
            assert r3.articles_inserted == 0
            assert r3.articles_updated == 1
            versions = session.execute(select(ArticleVersion)).scalars().all()
            assert len(versions) == 1
            assert versions[0].version_number == 1
            assert "Synthetic excerpt" in versions[0].content

        # Run 4: revert feed back to old excerpt -> must NOT ping-pong update
        mock.get("https://regulator.example.test/feed.xml").mock(
            return_value=httpx.Response(
                200, content=SAMPLE_RSS_PRIMARY, headers={"content-type": "application/xml"}
            )
        )
        with (
            session_factory() as session,
            SafeFeedFetcher(resolve_dns=False, max_retries=0, backoff_base_seconds=0.0) as fetcher,
        ):
            r4 = run_ingestion(session, registry, settings, fetcher)
            assert r4.articles_inserted == 0
            assert r4.articles_updated == 0
            assert len(session.execute(select(ArticleVersion)).scalars().all()) == 1
            assert len(session.execute(select(ArticleDuplicate)).scalars().all()) == 1

    engine.dispose()


def test_pipeline_isolates_failing_source(tmp_path: Path) -> None:
    settings = make_test_settings(tmp_path)
    registry = make_test_registry()
    engine = create_db_engine(settings.database_url)
    init_db(engine)
    session_factory = create_session_factory(engine)

    with respx.mock() as mock:
        mock.get("https://regulator.example.test/feed.xml").mock(
            return_value=httpx.Response(
                200, content=SAMPLE_RSS_PRIMARY, headers={"content-type": "application/xml"}
            )
        )
        mock.get("https://publisher.example.test/rss.xml").mock(
            return_value=httpx.Response(403, text="Forbidden")
        )
        with (
            session_factory() as session,
            SafeFeedFetcher(resolve_dns=False, max_retries=0, backoff_base_seconds=0.0) as fetcher,
        ):
            report = run_ingestion(session, registry, settings, fetcher)
            assert report.status == "partial_failure"
            assert report.sources_succeeded == 1
            assert report.sources_failed == 1
            assert report.articles_inserted == 2

            failed_src = session.get(Source, "test_media")
            assert failed_src is not None
            assert failed_src.last_failed_fetch is not None
            assert failed_src.last_error is not None and "403" in failed_src.last_error

            run_row = session.get(IngestionRun, report.run_id)
            assert run_row is not None and run_row.status == "partial_failure"

    engine.dispose()
