"""Idempotent Phase 1 news ingestion pipeline."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.database.models import (
    Article,
    ArticleDuplicate,
    ArticleVersion,
    IngestionRun,
    Source,
    utc_now,
)
from app.ingestion.fetcher import FeedFetchError, SafeFeedFetcher, UnsafeURLError
from app.ingestion.parser import parse_feed
from app.ingestion.registry import SourceConfig, SourceRegistry, sync_sources_to_db
from app.preprocessing.cleaner import canonicalize_url, normalize_title, strip_html
from app.preprocessing.dedup import compute_content_hash, find_near_duplicate_title

logger = logging.getLogger(__name__)


@dataclass
class SourceRunResult:
    source_id: str
    ok: bool
    items_seen: int = 0
    inserted: int = 0
    updated: int = 0
    duplicates_skipped: int = 0
    error: str | None = None


@dataclass
class PipelineReport:
    run_id: str
    status: str
    sources_attempted: int
    sources_succeeded: int
    sources_failed: int
    items_seen: int
    articles_inserted: int
    articles_updated: int
    duplicates_skipped: int
    duration_seconds: float
    errors: list[dict[str, Any]] = field(default_factory=list)
    per_source: list[SourceRunResult] = field(default_factory=list)


def _determine_content_status(title: str, content: str) -> str:
    if content:
        return "rss_excerpt_only"
    if title:
        return "title_only"
    return "empty"


def _record_duplicate_once(
    session: Session,
    *,
    canonical_article_id: str,
    duplicate_url: str,
    match_type: str,
    similarity_score: float,
    detected_at_utc: object,
) -> None:
    """Log a duplicate relationship only once per (canonical, url, match_type)."""
    exists = session.execute(
        select(ArticleDuplicate.duplicate_id)
        .where(
            ArticleDuplicate.canonical_article_id == canonical_article_id,
            ArticleDuplicate.duplicate_url == duplicate_url,
            ArticleDuplicate.match_type == match_type,
        )
        .limit(1)
    ).scalar_one_or_none()
    if exists is None:
        session.add(
            ArticleDuplicate(
                article_id=None,
                canonical_article_id=canonical_article_id,
                duplicate_url=duplicate_url,
                match_type=match_type,
                similarity_score=similarity_score,
                detected_at_utc=detected_at_utc,
            )
        )


def _process_source(
    session: Session,
    cfg: SourceConfig,
    fetcher: SafeFeedFetcher,
    settings: Settings,
    run_id: str,
) -> SourceRunResult:
    assert cfg.feed_url is not None
    result = SourceRunResult(source_id=cfg.source_id, ok=False)
    user_agent = (
        settings.sec_user_agent
        if cfg.requires_descriptive_user_agent
        else settings.http_user_agent
    )

    fetched = fetcher.fetch(
        cfg.feed_url,
        source_id=cfg.source_id,
        user_agent=user_agent,
        rate_limit_rps=cfg.rate_limit_rps,
    )
    raw_items = parse_feed(fetched.body, default_timezone=cfg.default_timezone)
    result.items_seen = len(raw_items)

    # Preload recent candidate titles (last 14 days) for near-duplicate baseline check.
    cutoff = utc_now() - timedelta(days=14)
    recent_candidates: list[tuple[str, str]] = list(
        session.execute(
            select(Article.article_id, Article.title_normalized).where(
                Article.fetched_at_utc >= cutoff
            )
        ).all()
    )

    now = utc_now()
    for item in raw_items:
        title = strip_html(item.title)
        if not title:
            continue
        try:
            canon_url = canonicalize_url(item.url)
        except ValueError as exc:
            logger.warning(
                "skipping_invalid_article_url",
                extra={"source_id": cfg.source_id, "url": item.url, "error": str(exc)},
            )
            continue

        content = strip_html(item.summary)
        title_norm = normalize_title(title)
        content_hash = compute_content_hash(title, content)
        content_status = _determine_content_status(title, content)

        # 1. Same canonical_url check (idempotent skip or versioned content update)
        existing_url = session.execute(
            select(Article).where(Article.canonical_url == canon_url)
        ).scalar_one_or_none()
        if existing_url is not None:
            if existing_url.content_hash == content_hash:
                result.duplicates_skipped += 1
                continue
            # Ignore previously seen hash snapshots (prevents cross-feed ping-pong updates).
            seen_hash = session.execute(
                select(ArticleVersion.version_id)
                .where(
                    ArticleVersion.article_id == existing_url.article_id,
                    ArticleVersion.content_hash == content_hash,
                )
                .limit(1)
            ).scalar_one_or_none()
            if seen_hash is not None:
                result.duplicates_skipped += 1
                continue
            # Content genuinely mutated at same canonical URL: snapshot before updating.
            session.add(
                ArticleVersion(
                    article_id=existing_url.article_id,
                    version_number=existing_url.version_number,
                    title=existing_url.title,
                    content=existing_url.content,
                    content_hash=existing_url.content_hash,
                    recorded_at_utc=now,
                )
            )
            existing_url.version_number += 1
            existing_url.title = title
            existing_url.title_normalized = title_norm
            existing_url.content = content
            existing_url.content_hash = content_hash
            existing_url.content_status = content_status
            existing_url.updated_at_utc = now
            result.updated += 1
            continue

        # 2. Exact content_hash match across different URLs (syndication / duplicate feed item)
        existing_hash = session.execute(
            select(Article).where(Article.content_hash == content_hash).limit(1)
        ).scalar_one_or_none()
        if existing_hash is not None:
            _record_duplicate_once(
                session,
                canonical_article_id=existing_hash.article_id,
                duplicate_url=canon_url,
                match_type="content_hash",
                similarity_score=1.0,
                detected_at_utc=now,
            )
            result.duplicates_skipped += 1
            continue

        # 3. Baseline normalized-title Jaccard near-duplicate check
        near = find_near_duplicate_title(
            title_norm,
            recent_candidates,
            threshold=settings.near_dup_jaccard_threshold,
        )
        if near is not None:
            matched_id, sim_score = near
            _record_duplicate_once(
                session,
                canonical_article_id=matched_id,
                duplicate_url=canon_url,
                match_type="title_jaccard",
                similarity_score=sim_score,
                detected_at_utc=now,
            )
            result.duplicates_skipped += 1
            continue

        article = Article(
            source_id=cfg.source_id,
            external_guid=item.external_guid,
            title=title,
            title_normalized=title_norm,
            original_url=item.url,
            canonical_url=canon_url,
            author=item.author,
            published_at_utc=item.timestamp.published_at_utc,
            published_at_raw=item.timestamp.published_at_raw,
            published_timezone=item.timestamp.published_timezone,
            timestamp_tz_source=item.timestamp.timestamp_tz_source,
            timestamp_precision=item.timestamp.timestamp_precision,
            fetched_at_utc=now,
            updated_at_utc=now,
            content=content,
            content_hash=content_hash,
            language=cfg.language,
            content_status=content_status,
            access_status="ok",
            provenance={
                "feed_url": fetched.final_url,
                "ingestion_run_id": run_id,
                "extraction_method": "rss_feed_only",
                "original_content_type": fetched.content_type,
            },
            license_metadata={
                "permissions": cfg.content_permissions,
                "authority_tier": cfg.authority_tier,
                "allow_full_text_fetch": False,
                "attribution_required": True,
            },
            version_number=1,
        )
        session.add(article)
        session.flush()
        recent_candidates.append((article.article_id, title_norm))
        result.inserted += 1

    src_row = session.get(Source, cfg.source_id)
    if src_row is not None:
        src_row.last_successful_fetch = now
        src_row.last_error = None
    result.ok = True
    return result


def run_ingestion(
    session: Session,
    registry: SourceRegistry,
    settings: Settings,
    fetcher: SafeFeedFetcher,
    *,
    source_ids: list[str] | None = None,
    trigger_type: str = "cli",
) -> PipelineReport:
    """Execute one idempotent ingestion run across all selected enabled sources."""
    started_at = utc_now()
    sync_sources_to_db(session, registry)

    selected = registry.enabled_sources(source_ids)
    run = IngestionRun(
        started_at_utc=started_at,
        trigger_type=trigger_type,
        status="running",
        sources_attempted=len(selected),
    )
    session.add(run)
    session.commit()

    per_source: list[SourceRunResult] = []
    errors: list[dict[str, Any]] = []
    total_seen = total_inserted = total_updated = total_dups = 0
    succeeded = failed = 0

    for cfg in selected:
        try:
            src_result = _process_source(session, cfg, fetcher, settings, run.run_id)
            session.commit()
            per_source.append(src_result)
            succeeded += 1
            total_seen += src_result.items_seen
            total_inserted += src_result.inserted
            total_updated += src_result.updated
            total_dups += src_result.duplicates_skipped
            logger.info(
                "source_ingested",
                extra={
                    "run_id": run.run_id,
                    "source_id": cfg.source_id,
                    "items_seen": src_result.items_seen,
                    "inserted": src_result.inserted,
                    "updated": src_result.updated,
                    "duplicates_skipped": src_result.duplicates_skipped,
                },
            )
        except (FeedFetchError, UnsafeURLError, ValueError) as exc:
            session.rollback()
            err_msg = f"{type(exc).__name__}: {exc}"
            failed += 1
            errors.append({"source_id": cfg.source_id, "error": err_msg})
            per_source.append(SourceRunResult(source_id=cfg.source_id, ok=False, error=err_msg))
            src_row = session.get(Source, cfg.source_id)
            if src_row is not None:
                src_row.last_failed_fetch = utc_now()
                src_row.last_error = err_msg
                session.commit()
            logger.error(
                "source_failed",
                extra={"run_id": run.run_id, "source_id": cfg.source_id, "error": err_msg},
            )

    finished_at = utc_now()
    if failed == 0:
        status = "completed"
    elif succeeded > 0:
        status = "partial_failure"
    else:
        status = "failed"

    run.finished_at_utc = finished_at
    run.status = status
    run.sources_succeeded = succeeded
    run.sources_failed = failed
    run.items_seen = total_seen
    run.articles_inserted = total_inserted
    run.articles_updated = total_updated
    run.duplicates_skipped = total_dups
    run.errors_json = errors
    session.commit()

    duration = round((finished_at - started_at).total_seconds(), 2)
    return PipelineReport(
        run_id=run.run_id,
        status=status,
        sources_attempted=len(selected),
        sources_succeeded=succeeded,
        sources_failed=failed,
        items_seen=total_seen,
        articles_inserted=total_inserted,
        articles_updated=total_updated,
        duplicates_skipped=total_dups,
        duration_seconds=duration,
        errors=errors,
        per_source=per_source,
    )
