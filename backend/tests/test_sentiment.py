"""Offline unit & integration tests for Phase 4 sentiment & entity-aware clause splitting."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import select

from app.core.config import PROJECT_ROOT
from app.database.models import Article, SentimentResult, Source
from app.database.session import create_db_engine, create_session_factory, init_db
from app.entities.extractor import FinancialEntityExtractor
from app.entities.pipeline import run_entity_extraction
from app.entities.registry import load_entity_registry
from app.sentiment.analyzers import LexiconBaselineAnalyzer, extract_entity_clause
from app.sentiment.pipeline import (
    compare_sentiment_models,
    run_sentiment_analysis,
    summarize_sentiment,
)
from tests.conftest import make_test_settings


def test_contrastive_clause_separates_competing_companies() -> None:
    text = "NVIDIA gains market share while AMD faces declining sales."
    clause_nvda = extract_entity_clause(text, "NVIDIA", fallback_snippet=text)
    clause_amd = extract_entity_clause(text, "AMD", fallback_snippet=text)
    assert "gains" in clause_nvda and "declining" not in clause_nvda
    assert "declining" in clause_amd and "gains" not in clause_amd

    lex = LexiconBaselineAnalyzer()
    assert lex.predict_one(clause_nvda).label == "positive"
    assert lex.predict_one(clause_amd).label == "negative"


def test_lexicon_negation_handling() -> None:
    lex = LexiconBaselineAnalyzer()
    assert lex.predict_one("Revenue growth surged strongly").label == "positive"
    assert lex.predict_one("No growth expected next quarter").label == "negative"
    assert lex.predict_one("Board meeting scheduled for Tuesday").label == "neutral"


def test_entity_aware_sentiment_pipeline_persists_distinct_company_labels(tmp_path: Path) -> None:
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
                article_id="a1",
                source_id="s1",
                title="NVIDIA gains market share while AMD faces declining sales",
                title_normalized="nvidia gains market share while amd faces declining sales",
                original_url="https://s1.example.test/1",
                canonical_url="https://s1.example.test/1",
                published_at_utc=datetime(2026, 12, 22, 12, 0, tzinfo=UTC),
                content="",
                content_hash="h1",
                content_status="title_only",
                provenance={},
                license_metadata={},
            )
        )
        session.commit()

        run_entity_extraction(session, reg, extractor)
        report = run_sentiment_analysis(session, LexiconBaselineAnalyzer())
        assert report.articles_scored == 1
        assert report.entity_sentiments_scored == 2

        ent_rows = session.execute(
            select(SentimentResult).where(SentimentResult.scope == "entity")
        ).scalars().all()
        by_company = {r.company_id: r.label for r in ent_rows}
        assert by_company["nvidia"] == "positive"
        assert by_company["amd"] == "negative"

        cmp_res = compare_sentiment_models(session, "lexicon-baseline-v1", "lexicon-baseline-v1")
        assert cmp_res["agreement_rate"] == 1.0

        summary = summarize_sentiment(session, "lexicon-baseline-v1")
        assert len(summary["by_company"]) == 2  # type: ignore[arg-type]

    engine.dispose()
