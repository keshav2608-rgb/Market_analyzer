"""Batch runner persisting extracted entities and financial events to the relational DB."""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.database.models import Article, ArticleEntity, FinancialEvent, utc_now
from app.entities.extractor import FinancialEntityExtractor, classify_events
from app.entities.registry import EntityRegistry, sync_entity_registry_to_db


@dataclass(frozen=True)
class EntityExtractionReport:
    articles_processed: int
    total_entity_rows: int
    resolved_company_mentions: int
    regulator_institution_mentions: int
    spacy_ner_mentions: int
    total_event_rows: int
    articles_with_events: int
    elapsed_seconds: float
    top_resolved: list[tuple[str, int]]
    top_unmapped_orgs: list[tuple[str, int]]
    events_by_type: dict[str, int]


def run_entity_extraction(
    session: Session,
    registry: EntityRegistry,
    extractor: FinancialEntityExtractor,
    *,
    rebuild: bool = True,
) -> EntityExtractionReport:
    """Run NER, verified ticker resolution, and event classification across all articles."""
    t0 = time.perf_counter()
    sync_entity_registry_to_db(session, registry)

    if rebuild:
        session.execute(delete(ArticleEntity))
        session.execute(delete(FinancialEvent))
        session.commit()

    articles = list(
        session.execute(select(Article).order_by(Article.fetched_at_utc, Article.article_id))
        .scalars()
        .all()
    )

    now = utc_now()
    resolved_counts: Counter[str] = Counter()
    unmapped_org_counts: Counter[str] = Counter()
    event_counts: Counter[str] = Counter()
    company_mentions = reg_mentions = spacy_mentions = 0
    total_entities = total_events = articles_with_events = 0

    for art in articles:
        entities = extractor.extract_article_entities(art.title, art.content)
        for ent in entities:
            session.add(
                ArticleEntity(
                    article_id=art.article_id,
                    company_id=ent.company_id,
                    entity_type=ent.entity_type,
                    entity_text=ent.entity_text,
                    normalized_name=ent.normalized_name,
                    ticker_symbol=ent.ticker_symbol,
                    exchange=ent.exchange,
                    sector_id=ent.sector_id,
                    country=ent.country,
                    source_field=ent.source_field,
                    start_char=ent.start_char,
                    end_char=ent.end_char,
                    evidence_text=ent.evidence_text,
                    match_method=ent.match_method,
                    confidence=ent.confidence,
                    created_at_utc=now,
                )
            )
            total_entities += 1
            if ent.company_id is not None:
                label = (
                    f"{ent.normalized_name} ({ent.ticker_symbol})"
                    if ent.ticker_symbol
                    else ent.normalized_name
                )
                resolved_counts[label] += 1
                if ent.entity_type == "company":
                    company_mentions += 1
                else:
                    reg_mentions += 1
            else:
                spacy_mentions += 1
                if ent.entity_type == "org_unmapped":
                    unmapped_org_counts[ent.normalized_name] += 1

        events = classify_events(art.title, art.content)
        if events:
            articles_with_events += 1
        for ev in events:
            session.add(
                FinancialEvent(
                    article_id=art.article_id,
                    event_type=ev.event_type,
                    source_field=ev.source_field,
                    start_char=ev.start_char,
                    end_char=ev.end_char,
                    evidence_text=ev.evidence_text,
                    confidence=ev.confidence,
                    classifier_version=ev.classifier_version,
                    created_at_utc=now,
                )
            )
            total_events += 1
            event_counts[ev.event_type] += 1

    session.commit()
    elapsed = round(time.perf_counter() - t0, 3)
    return EntityExtractionReport(
        articles_processed=len(articles),
        total_entity_rows=total_entities,
        resolved_company_mentions=company_mentions,
        regulator_institution_mentions=reg_mentions,
        spacy_ner_mentions=spacy_mentions,
        total_event_rows=total_events,
        articles_with_events=articles_with_events,
        elapsed_seconds=elapsed,
        top_resolved=resolved_counts.most_common(15),
        top_unmapped_orgs=unmapped_org_counts.most_common(15),
        events_by_type=dict(event_counts.most_common()),
    )
