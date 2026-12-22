"""Batch runner for article-level and entity-aware sentiment plus aggregations."""

from __future__ import annotations

import time
from collections import Counter, defaultdict
from dataclasses import dataclass

from sqlalchemy import case, delete, func, select
from sqlalchemy.orm import Session

from app.database.models import Article, ArticleEntity, Company, SentimentResult, utc_now
from app.sentiment.analyzers import SentimentAnalyzer, extract_entity_clause


@dataclass(frozen=True)
class SentimentRunReport:
    model_name: str
    articles_scored: int
    entity_sentiments_scored: int
    elapsed_seconds: float
    ms_per_item: float
    article_label_counts: dict[str, int]
    entity_label_counts: dict[str, int]


def _article_text(art: Article) -> str:
    if art.content.strip():
        return f"{art.title.strip()}. {art.content.strip()}"
    return art.title.strip()


def run_sentiment_analysis(
    session: Session,
    analyzer: SentimentAnalyzer,
    *,
    batch_size: int = 16,
    include_entities: bool = True,
) -> SentimentRunReport:
    """Score all articles (and resolved company mentions) and persist results for model_name."""
    t0 = time.perf_counter()
    # Clean rebuild for this model_name (derived, rebuildable data).
    session.execute(
        delete(SentimentResult).where(SentimentResult.model_name == analyzer.model_name)
    )
    session.commit()

    articles = list(
        session.execute(select(Article).order_by(Article.fetched_at_utc, Article.article_id))
        .scalars()
        .all()
    )
    article_by_id = {a.article_id: a for a in articles}
    article_texts = [_article_text(a) for a in articles]
    article_preds = analyzer.predict_batch(article_texts, batch_size=batch_size)

    now = utc_now()
    art_counts: Counter[str] = Counter()
    for art, text, pred in zip(articles, article_texts, article_preds, strict=True):
        art_counts[pred.label] += 1
        session.add(
            SentimentResult(
                article_id=art.article_id,
                scope="article",
                company_id=None,
                sector_id=None,
                model_name=analyzer.model_name,
                label=pred.label,
                confidence=pred.confidence,
                score_positive=pred.score_positive,
                score_neutral=pred.score_neutral,
                score_negative=pred.score_negative,
                polarity=pred.polarity,
                evidence_text=text[:300],
                created_at_utc=now,
            )
        )

    ent_counts: Counter[str] = Counter()
    ent_scored = 0
    if include_entities:
        # Score resolved companies (entity_type='company') using contrastive clause extraction.
        ent_rows = list(
            session.execute(
                select(ArticleEntity).where(
                    ArticleEntity.company_id.is_not(None),
                    ArticleEntity.entity_type == "company",
                )
            )
            .scalars()
            .all()
        )
        clause_inputs: list[tuple[ArticleEntity, str]] = []
        for ent in ent_rows:
            art = article_by_id.get(ent.article_id)
            if art is None:
                continue
            source_text = art.title if ent.source_field == "title" else art.content
            clause = extract_entity_clause(
                source_text, ent.entity_text, fallback_snippet=ent.evidence_text
            )
            clause_inputs.append((ent, clause))

        if clause_inputs:
            ent_preds = analyzer.predict_batch(
                [c for _e, c in clause_inputs], batch_size=batch_size
            )
            for (ent, clause), pred in zip(clause_inputs, ent_preds, strict=True):
                ent_counts[pred.label] += 1
                ent_scored += 1
                session.add(
                    SentimentResult(
                        article_id=ent.article_id,
                        scope="entity",
                        company_id=ent.company_id,
                        sector_id=ent.sector_id,
                        model_name=analyzer.model_name,
                        label=pred.label,
                        confidence=pred.confidence,
                        score_positive=pred.score_positive,
                        score_neutral=pred.score_neutral,
                        score_negative=pred.score_negative,
                        polarity=pred.polarity,
                        evidence_text=clause[:300],
                        created_at_utc=now,
                    )
                )

    session.commit()
    elapsed = round(time.perf_counter() - t0, 3)
    total_items = len(articles) + ent_scored
    ms_per = round((elapsed * 1000.0) / max(total_items, 1), 2)
    return SentimentRunReport(
        model_name=analyzer.model_name,
        articles_scored=len(articles),
        entity_sentiments_scored=ent_scored,
        elapsed_seconds=elapsed,
        ms_per_item=ms_per,
        article_label_counts=dict(art_counts),
        entity_label_counts=dict(ent_counts),
    )


def compare_sentiment_models(
    session: Session, model_a: str, model_b: str
) -> dict[str, object]:
    """Compute agreement & confusion matrix between two stored article-level sentiment runs."""
    labels = ["positive", "neutral", "negative"]
    rows_a = dict(
        session.execute(
            select(SentimentResult.article_id, SentimentResult.label).where(
                SentimentResult.model_name == model_a, SentimentResult.scope == "article"
            )
        ).all()
    )
    rows_b = dict(
        session.execute(
            select(SentimentResult.article_id, SentimentResult.label).where(
                SentimentResult.model_name == model_b, SentimentResult.scope == "article"
            )
        ).all()
    )
    common = sorted(set(rows_a) & set(rows_b))
    if not common:
        return {"compared_articles": 0, "agreement_rate": None, "confusion_matrix": {}}

    agree = sum(1 for aid in common if rows_a[aid] == rows_b[aid])
    matrix: dict[str, dict[str, int]] = defaultdict(lambda: dict.fromkeys(labels, 0))
    for aid in common:
        matrix[rows_a[aid]][rows_b[aid]] += 1

    return {
        "model_a_rows": model_a,
        "model_b_cols": model_b,
        "compared_articles": len(common),
        "agreement_rate": round(agree / len(common), 4),
        "note": "Inter-model agreement only — NOT ground-truth accuracy (no human labels yet).",
        "confusion_matrix": {k: matrix[k] for k in labels},
    }


def summarize_sentiment(session: Session, model_name: str) -> dict[str, object]:
    """Return company, sector, and daily time-series sentiment aggregations."""
    by_company = [
        {
            "company": name,
            "mentions": int(cnt),
            "avg_polarity": round(float(avg_pol), 4),
            "positive": int(pos),
            "neutral": int(neu),
            "negative": int(neg),
        }
        for name, cnt, avg_pol, pos, neu, neg in session.execute(
            select(
                Company.canonical_name,
                func.count(SentimentResult.sentiment_id),
                func.avg(SentimentResult.polarity),
                func.sum(case((SentimentResult.label == "positive", 1), else_=0)),
                func.sum(case((SentimentResult.label == "neutral", 1), else_=0)),
                func.sum(case((SentimentResult.label == "negative", 1), else_=0)),
            )
            .join(Company, Company.company_id == SentimentResult.company_id)
            .where(SentimentResult.model_name == model_name, SentimentResult.scope == "entity")
            .group_by(Company.canonical_name)
            .order_by(func.count(SentimentResult.sentiment_id).desc())
            .limit(15)
        ).all()
    ]
    by_sector = [
        {
            "sector_id": sec,
            "mentions": int(cnt),
            "avg_polarity": round(float(avg_pol), 4),
        }
        for sec, cnt, avg_pol in session.execute(
            select(
                SentimentResult.sector_id,
                func.count(SentimentResult.sentiment_id),
                func.avg(SentimentResult.polarity),
            )
            .where(
                SentimentResult.model_name == model_name,
                SentimentResult.scope == "entity",
                SentimentResult.sector_id.is_not(None),
            )
            .group_by(SentimentResult.sector_id)
            .order_by(func.count(SentimentResult.sentiment_id).desc())
        ).all()
    ]
    return {
        "model_name": model_name,
        "by_company": by_company,
        "by_sector": by_sector,
        "note": "Sentiment reflects news text polarity only; never a guaranteed price predictor.",
    }
