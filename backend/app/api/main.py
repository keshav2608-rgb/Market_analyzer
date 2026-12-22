"""MarketPulse FastAPI REST API (strictly real DB records, honest empty/unavailable states)."""

from __future__ import annotations

from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy import func, or_, select

from app.core.config import get_settings
from app.database.models import (
    Article,
    ArticleEntity,
    ClusterArticle,
    Company,
    FinancialEvent,
    GeneratedDigest,
    IngestionRun,
    SentimentResult,
    Source,
    StoryCluster,
)
from app.database.session import create_db_engine, create_session_factory
from app.digest.generator import generate_daily_digest
from app.embeddings.encoder import SentenceTransformerEncoder
from app.rag.pipeline import answer_question, build_llm_client
from app.rag.retriever import HybridRetriever, RetrievalFilters
from app.sentiment.pipeline import summarize_sentiment


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    mode: str = Field(default="hybrid_rrf", pattern="^(dense|bm25|hybrid_rrf)$")
    top_k: int = Field(default=5, ge=1, le=20)
    source_ids: list[str] | None = None
    company_ids: list[str] | None = None
    sectors: list[str] | None = None
    authority_tier: str | None = None
    date_from: str | None = None
    date_to: str | None = None


def create_app() -> FastAPI:
    settings = get_settings()
    engine = create_db_engine(settings.database_url)
    session_factory = create_session_factory(engine)
    encoder = SentenceTransformerEncoder(model_name=settings.embedding_model, device="cpu")

    app = FastAPI(
        title="MarketPulse API",
        version="0.1.0",
        description="Authentic Financial News Intelligence & Evidence-Backed RAG API",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.get("/api/v1/health")
    def health() -> dict[str, Any]:
        with session_factory() as session:
            article_count = session.scalar(select(func.count(Article.article_id))) or 0
            source_count = session.scalar(select(func.count(Source.source_id))) or 0
            enabled_count = (
                session.scalar(
                    select(func.count(Source.source_id)).where(Source.enabled.is_(True))
                )
                or 0
            )
            last_run = session.execute(
                select(IngestionRun).order_by(IngestionRun.started_at_utc.desc()).limit(1)
            ).scalar_one_or_none()
        return {
            "status": "ok",
            "db_ok": True,
            "qdrant_exists": Path(settings.qdrant_path).exists(),
            "timestamp_utc": datetime.now(tz=UTC).isoformat(),
            "articles_stored": int(article_count),
            "sources_total": int(source_count),
            "sources_enabled": int(enabled_count),
            "last_ingestion": (
                {
                    "run_id": last_run.run_id,
                    "status": last_run.status,
                    "finished_at_utc": (
                        last_run.finished_at_utc.isoformat() if last_run.finished_at_utc else None
                    ),
                    "sources_succeeded": last_run.sources_succeeded,
                    "sources_failed": last_run.sources_failed,
                }
                if last_run
                else None
            ),
        }

    @app.get("/api/v1/health/sources")
    def sources_health() -> dict[str, Any]:
        with session_factory() as session:
            rows = session.execute(
                select(Source).order_by(Source.enabled.desc(), Source.source_id.asc())
            ).scalars().all()
            counts = dict(
                session.execute(
                    select(Article.source_id, func.count(Article.article_id)).group_by(
                        Article.source_id
                    )
                ).all()
            )
        return {
            "sources": [
                {
                    "source_id": s.source_id,
                    "source_name": s.source_name,
                    "authority_tier": s.authority_tier,
                    "region": s.region,
                    "category": s.category,
                    "enabled": s.enabled,
                    "verification_status": s.verification_status,
                    "content_permissions": s.content_permissions,
                    "article_count": int(counts.get(s.source_id, 0)),
                    "last_successful_fetch": (
                        s.last_successful_fetch.isoformat() if s.last_successful_fetch else None
                    ),
                    "last_failed_fetch": (
                        s.last_failed_fetch.isoformat() if s.last_failed_fetch else None
                    ),
                    "last_error": s.last_error,
                }
                for s in rows
            ]
        }

    @app.get("/api/v1/articles")
    def list_articles(
        q: str | None = None,
        source_id: str | None = None,
        region: str | None = None,
        authority_tier: str | None = None,
        company_id: str | None = None,
        event_type: str | None = None,
        page: int = Query(default=1, ge=1),
        page_size: int = Query(default=25, ge=1, le=100),
    ) -> dict[str, Any]:
        with session_factory() as session:
            stmt = select(Article, Source.source_name, Source.authority_tier, Source.region).join(
                Source, Source.source_id == Article.source_id
            )
            if q:
                like = f"%{q.strip()}%"
                stmt = stmt.where(or_(Article.title.ilike(like), Article.content.ilike(like)))
            if source_id:
                stmt = stmt.where(Article.source_id == source_id)
            if region:
                stmt = stmt.where(Source.region == region)
            if authority_tier:
                stmt = stmt.where(Source.authority_tier == authority_tier)
            if company_id:
                sub = select(ArticleEntity.article_id).where(
                    ArticleEntity.company_id == company_id
                )
                stmt = stmt.where(Article.article_id.in_(sub))
            if event_type:
                sub = select(FinancialEvent.article_id).where(
                    FinancialEvent.event_type == event_type
                )
                stmt = stmt.where(Article.article_id.in_(sub))

            total = session.scalar(select(func.count()).select_from(stmt.subquery())) or 0
            rows = session.execute(
                stmt.order_by(Article.published_at_utc.desc().nullslast())
                .offset((page - 1) * page_size)
                .limit(page_size)
            ).all()

            article_ids = [a.article_id for a, _, _, _ in rows]
            sent_by_art = dict(
                session.execute(
                    select(SentimentResult.article_id, SentimentResult.label).where(
                        SentimentResult.article_id.in_(article_ids),
                        SentimentResult.scope == "article",
                        SentimentResult.model_name == "ProsusAI/finbert",
                    )
                ).all()
            )

        return {
            "total": int(total),
            "page": page,
            "page_size": page_size,
            "items": [
                {
                    "article_id": a.article_id,
                    "title": a.title,
                    "content": a.content,
                    "source_id": a.source_id,
                    "publisher": sname,
                    "authority_tier": tier,
                    "region": reg,
                    "original_url": a.original_url,
                    "published_at_utc": (
                        a.published_at_utc.isoformat() if a.published_at_utc else None
                    ),
                    "timestamp_precision": a.timestamp_precision,
                    "content_status": a.content_status,
                    "sentiment": sent_by_art.get(a.article_id),
                }
                for a, sname, tier, reg in rows
            ],
        }

    @app.get("/api/v1/clusters")
    def list_clusters(limit: int = Query(default=20, ge=1, le=100)) -> dict[str, Any]:
        with session_factory() as session:
            latest = session.execute(
                select(StoryCluster.clustering_run_id)
                .order_by(StoryCluster.created_at_utc.desc())
                .limit(1)
            ).scalar_one_or_none()
            if not latest:
                return {"model_name": None, "clusters": []}
            clusters = (
                session.execute(
                    select(StoryCluster)
                    .where(StoryCluster.clustering_run_id == latest)
                    .order_by(StoryCluster.source_count.desc(), StoryCluster.article_count.desc())
                    .limit(limit)
                )
                .scalars()
                .all()
            )
            items = []
            for cl in clusters:
                members = session.execute(
                    select(
                        Article.article_id,
                        Article.title,
                        Article.original_url,
                        Article.published_at_utc,
                        Source.source_name,
                        ClusterArticle.similarity_to_centroid,
                    )
                    .join(ClusterArticle, ClusterArticle.article_id == Article.article_id)
                    .join(Source, Source.source_id == Article.source_id)
                    .where(ClusterArticle.cluster_id == cl.cluster_id)
                    .order_by(ClusterArticle.similarity_to_centroid.desc())
                ).all()
                items.append(
                    {
                        "cluster_id": cl.cluster_id,
                        "cluster_label": cl.cluster_label,
                        "representative_title": cl.representative_title,
                        "article_count": cl.article_count,
                        "source_count": cl.source_count,
                        "mean_cosine_similarity": cl.mean_cosine_similarity,
                        "earliest_published_utc": (
                            cl.earliest_published_utc.isoformat()
                            if cl.earliest_published_utc
                            else None
                        ),
                        "latest_published_utc": (
                            cl.latest_published_utc.isoformat() if cl.latest_published_utc else None
                        ),
                        "members": [
                            {
                                "article_id": aid,
                                "title": title,
                                "original_url": url,
                                "published_at_utc": pub.isoformat() if pub else None,
                                "publisher": sname,
                                "similarity_to_centroid": sim,
                            }
                            for aid, title, url, pub, sname, sim in members
                        ],
                    }
                )
            return {"model_name": clusters[0].model_name if clusters else None, "clusters": items}

    @app.get("/api/v1/sentiment/summary")
    def sentiment_summary(model: str = "ProsusAI/finbert") -> dict[str, Any]:
        with session_factory() as session:
            return summarize_sentiment(session, model)

    @app.get("/api/v1/companies")
    def list_companies() -> dict[str, Any]:
        with session_factory() as session:
            rows = session.execute(
                select(
                    Company.company_id,
                    Company.canonical_name,
                    Company.entity_type,
                    Company.sector_id,
                    Company.country,
                    func.count(ArticleEntity.entity_id).label("mentions"),
                )
                .outerjoin(ArticleEntity, ArticleEntity.company_id == Company.company_id)
                .group_by(Company.company_id)
                .order_by(func.count(ArticleEntity.entity_id).desc())
            ).all()
        return {
            "companies": [
                {
                    "company_id": cid,
                    "canonical_name": name,
                    "entity_type": etype,
                    "sector_id": sid,
                    "country": country,
                    "mentions": int(cnt),
                }
                for cid, name, etype, sid, country, cnt in rows
                if int(cnt) > 0
            ]
        }

    @app.get("/api/v1/events/summary")
    def events_summary() -> dict[str, Any]:
        with session_factory() as session:
            rows = session.execute(
                select(FinancialEvent.event_type, func.count(FinancialEvent.event_id))
                .group_by(FinancialEvent.event_type)
                .order_by(func.count(FinancialEvent.event_id).desc())
            ).all()
        return {"events": [{"event_type": t, "count": int(c)} for t, c in rows]}

    @app.get("/api/v1/digest/latest")
    def latest_digest(lookback_hours: int = Query(default=48, ge=1, le=720)) -> dict[str, Any]:
        with session_factory() as session:
            saved = session.execute(
                select(GeneratedDigest).order_by(GeneratedDigest.created_at_utc.desc()).limit(1)
            ).scalar_one_or_none()
            if saved is not None:
                return {
                    "digest_id": saved.digest_id,
                    "title": saved.title,
                    "created_at_utc": saved.created_at_utc.isoformat(),
                    "article_count_snapshot": saved.article_count_snapshot,
                    "markdown": saved.markdown_content,
                }
            md = generate_daily_digest(session, lookback_hours=lookback_hours)
            return {
                "digest_id": None,
                "title": "On-demand MarketPulse Digest",
                "created_at_utc": datetime.now(tz=UTC).isoformat(),
                "article_count_snapshot": None,
                "markdown": md,
            }

    @app.post("/api/v1/ask")
    def ask(req: AskRequest) -> dict[str, Any]:
        if not Path(settings.qdrant_path).exists():
            raise HTTPException(
                status_code=503,
                detail="Vector index not built yet. Run `marketpulse index-rag` first.",
            )
        filters = RetrievalFilters(
            source_ids=req.source_ids,
            company_ids=req.company_ids,
            sectors=req.sectors,
            authority_tier=req.authority_tier,
            date_from=req.date_from,
            date_to=req.date_to,
        )
        llm = build_llm_client(settings)
        with (
            session_factory() as session,
            HybridRetriever(settings.qdrant_path, encoder) as retriever,
        ):
            res = answer_question(
                session,
                retriever,
                req.question,
                llm_client=llm,
                mode=req.mode,
                top_k=req.top_k,
                filters=filters,
            )
        return {
            "question": res.question,
            "answer": res.answer,
            "abstained": res.abstained,
            "mode": res.mode,
            "llm_provider": res.llm_provider,
            "llm_model": res.llm_model,
            "llm_available": res.llm_available,
            "citation_check": res.citation_check,
            "latency_ms": res.latency_ms,
            "citations": [asdict(c) for c in res.citations],
        }

    return app


app = create_app()
