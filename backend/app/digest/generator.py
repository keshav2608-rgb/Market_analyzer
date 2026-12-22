"""Builds a strictly cited Markdown daily digest from authoritative DB records.

Never invents headlines, causal claims, stock prices, or investment advice.
Clearly separates primary regulatory releases from secondary journalistic reporting.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import UTC, datetime, timedelta

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.database.models import (
    Article,
    ArticleEntity,
    Company,
    FinancialEvent,
    SentimentResult,
    Source,
    StoryCluster,
)


def generate_daily_digest(
    session: Session,
    *,
    sentiment_model: str = "ProsusAI/finbert",
    lookback_hours: int = 48,
    max_clusters: int = 8,
) -> str:
    """Render a fully cited Markdown market intelligence digest from real DB data."""
    now = datetime.now(tz=UTC)
    cutoff = now - timedelta(hours=lookback_hours)

    total_articles = session.scalar(select(func.count(Article.article_id))) or 0
    recent_primary = session.execute(
        select(Article, Source.source_name)
        .join(Source, Source.source_id == Article.source_id)
        .where(Source.authority_tier == "primary", Article.published_at_utc >= cutoff)
        .order_by(Article.published_at_utc.desc())
        .limit(8)
    ).all()

    latest_cluster_run = session.execute(
        select(StoryCluster.clustering_run_id)
        .order_by(StoryCluster.created_at_utc.desc())
        .limit(1)
    ).scalar_one_or_none()

    clusters = []
    if latest_cluster_run:
        clusters = list(
            session.execute(
                select(StoryCluster)
                .where(StoryCluster.clustering_run_id == latest_cluster_run)
                .order_by(StoryCluster.source_count.desc(), StoryCluster.article_count.desc())
                .limit(max_clusters)
            )
            .scalars()
            .all()
        )

    rep_articles = {
        a.article_id: (a, sname)
        for a, sname in session.execute(
            select(Article, Source.source_name)
            .join(Source, Source.source_id == Article.source_id)
            .where(Article.article_id.in_([c.representative_article_id for c in clusters]))
        ).all()
    }

    sent_rows = session.execute(
        select(
            Company.canonical_name,
            func.count(SentimentResult.sentiment_id),
            func.avg(SentimentResult.polarity),
        )
        .join(Company, Company.company_id == SentimentResult.company_id)
        .where(
            SentimentResult.model_name == sentiment_model,
            SentimentResult.scope == "entity",
        )
        .group_by(Company.canonical_name)
        .order_by(func.count(SentimentResult.sentiment_id).desc())
        .limit(10)
    ).all()

    event_counts = dict(
        session.execute(
            select(FinancialEvent.event_type, func.count(FinancialEvent.event_id))
            .group_by(FinancialEvent.event_type)
            .order_by(func.count(FinancialEvent.event_id).desc())
        ).all()
    )

    lines: list[str] = [
        f"# MarketPulse Daily Intelligence Digest ({now.strftime('%Y-%m-%d %H:%M UTC')})",
        "",
        "> **Authenticity Notice**: Every headline, timestamp, and URL below comes directly from "
        f"the MarketPulse authoritative database (`{total_articles}` authentic articles ingested). "
        "Reported claims are separated from primary regulatory releases. "
        "Sentiment reflects text polarity only and is **not** investment advice or "
        "price prediction.",
        "",
        "## 1. Official Primary & Regulatory Releases (Recent)",
    ]

    if not recent_primary:
        lines.append("- No primary regulatory releases inside the requested lookback window.")
    else:
        for art, sname in recent_primary:
            pub = art.published_at_utc.isoformat() if art.published_at_utc else "Date unavailable"
            prec = f" ({art.timestamp_precision})" if art.timestamp_precision != "datetime" else ""
            lines.append(f"- **{art.title}** — *{sname}* — `{pub}`{prec}  \n  {art.original_url}")

    lines.extend(["", "## 2. Top Multi-Source Story Clusters (Reported Coverage)"])
    if not clusters:
        lines.append("- No persisted story clusters found.")
    else:
        for cl in clusters:
            rep = rep_articles.get(cl.representative_article_id)
            if rep is None:
                continue
            art, sname = rep
            pub = art.published_at_utc.isoformat() if art.published_at_utc else "Date unavailable"
            lines.append(
                f"- **{cl.representative_title}** "
                f"({cl.article_count} articles, {cl.source_count} sources, "
                f"mean cos `{cl.mean_cosine_similarity}`) — *{sname}* — `{pub}`  \n"
                f"  {art.original_url}"
            )

    lines.extend(["", "## 3. Event Category Activity"])
    if not event_counts:
        lines.append("- No classified events found.")
    else:
        for ev_type, cnt in event_counts.items():
            lines.append(f"- `{ev_type}`: **{cnt}** mentions")

    lines.extend(["", f"## 4. Entity-Level Sentiment Summary (`{sentiment_model}`)"])
    if not sent_rows:
        lines.append("- No entity-level sentiment results available for this model.")
    else:
        lines.append("| Company | Mentions | Avg Polarity (-1 to +1) |")
        lines.append("|---|---:|---:|")
        for cname, cnt, avg_pol in sent_rows:
            lines.append(f"| {cname} | {int(cnt)} | {float(avg_pol):+.3f} |")

    # Collect top sector news counts directly from DB
    sector_map: dict[str, int] = defaultdict(int)
    for sec, cnt in session.execute(
        select(ArticleEntity.sector_id, func.count(ArticleEntity.entity_id))
        .where(ArticleEntity.sector_id.is_not(None), ArticleEntity.company_id.is_not(None))
        .group_by(ArticleEntity.sector_id)
    ).all():
        if sec:
            sector_map[sec] += int(cnt)

    if sector_map:
        lines.extend(["", "## 5. Sector Mention Volume"])
        for sec, cnt in sorted(sector_map.items(), key=lambda kv: kv[1], reverse=True):
            lines.append(f"- `{sec}`: **{cnt}** resolved mentions")

    lines.extend(
        [
            "",
            "---",
            "*Generated deterministically from verified MarketPulse database records. "
            "No live prices fabricated; no unsupported causal claims or investment advice.*",
        ]
    )
    return "\n".join(lines) + "\n"
