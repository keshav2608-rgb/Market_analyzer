"""Offline unit & integration tests for Phase 3 entity extraction, disambiguation, and events."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import select

from app.core.config import PROJECT_ROOT
from app.database.models import Article, ArticleEntity, Company, FinancialEvent, Source
from app.database.session import create_db_engine, create_session_factory, init_db
from app.entities.extractor import FinancialEntityExtractor, classify_events
from app.entities.pipeline import run_entity_extraction
from app.entities.registry import load_entity_registry
from tests.conftest import make_test_settings


def test_production_companies_yaml_valid() -> None:
    reg = load_entity_registry(PROJECT_ROOT / "config" / "companies.yaml")
    assert len(reg.sectors) >= 8
    assert len(reg.companies) >= 30
    ids = [c.company_id for c in reg.companies]
    assert len(ids) == len(set(ids))


def test_ambiguity_guards_and_evidence_spans() -> None:
    reg = load_entity_registry(PROJECT_ROOT / "config" / "companies.yaml")
    extractor = FinancialEntityExtractor(reg, spacy_nlp=None)

    # Ordinary English prose mentioning "apple" or "reliance" without financial context
    non_fin = extractor.extract_article_entities(
        "Doctors say eating an apple daily improves reliance on healthy habits",
        "Lowercase prose with ordinary words v, ma, ms, lt.",
    )
    assert non_fin == []

    # Financial context triggers ambiguous alias resolution with exact evidence spans
    fin = extractor.extract_article_entities(
        "Apple shares dip while NVIDIA ($NVDA) and RBI policy dominate headlines",
        "Analysts also track NSE: RELIANCE and Infosys earnings.",
    )
    by_id = {e.company_id: e for e in fin}
    assert "apple" in by_id and by_id["apple"].ticker_symbol == "AAPL"
    assert "nvidia" in by_id and by_id["nvidia"].match_method == "explicit_ticker"
    assert "rbi" in by_id and by_id["rbi"].entity_type == "regulator"
    assert "reliance" in by_id and by_id["reliance"].ticker_symbol == "RELIANCE"
    assert "infosys" in by_id and by_id["infosys"].ticker_symbol == "INFY"
    for ent in fin:
        assert ent.evidence_text
        assert ent.end_char > ent.start_char

    # Private company must NOT receive a fake ticker
    priv = extractor.extract_article_entities("SpaceX raises funding valuation", "")
    assert len(priv) == 1
    assert priv[0].company_id == "spacex"
    assert priv[0].ticker_symbol is None

    # S&P 500 index must NOT falsely map to S&P Global Ratings
    idx_only = extractor.extract_article_entities("S&P 500 rises 0.5% on strong hiring", "")
    assert all(e.company_id != "sp_global_ratings" for e in idx_only)


def test_event_classification_with_spans() -> None:
    events = classify_events(
        "SEBI overhauls SME IPO norms and FPI disclosure rules",
        "Board approved lower minimum application size.",
    )
    ev_types = {e.event_type for e in events}
    assert "regulatory_action" in ev_types
    assert "ipo_listing" in ev_types
    for ev in events:
        assert ev.evidence_text and ev.source_field == "title"


def test_entity_pipeline_persistence(tmp_path: Path) -> None:
    settings = make_test_settings(tmp_path)
    reg = load_entity_registry(PROJECT_ROOT / "config" / "companies.yaml")
    extractor = FinancialEntityExtractor(reg, spacy_nlp=None)
    engine = create_db_engine(settings.database_url)
    init_db(engine)
    session_factory = create_session_factory(engine)

    with session_factory() as session:
        session.add(
            Source(
                source_id="s1",
                source_name="Test Source",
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
        session.add(
            Article(
                article_id="art-1",
                source_id="s1",
                title="NVIDIA falls 5% as chip export curbs trigger AI stock selloff",
                title_normalized="nvidia falls 5 as chip export curbs trigger ai stock selloff",
                original_url="https://s1.example.test/1",
                canonical_url="https://s1.example.test/1",
                published_at_utc=datetime(2026, 12, 22, 12, 0, tzinfo=UTC),
                content="AMD shares also declined on regulatory export restrictions.",
                content_hash="h1",
                content_status="rss_excerpt_only",
                provenance={},
                license_metadata={},
            )
        )
        session.commit()

        report = run_entity_extraction(session, reg, extractor)
        assert report.articles_processed == 1
        assert report.resolved_company_mentions == 2
        assert len(session.execute(select(Company)).scalars().all()) >= 30
        assert len(session.execute(select(ArticleEntity)).scalars().all()) == 2
        events = session.execute(select(FinancialEvent)).scalars().all()
        assert {e.event_type for e in events} >= {"regulatory_action", "market_move"}

    engine.dispose()
