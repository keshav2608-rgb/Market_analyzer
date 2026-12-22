"""SQLAlchemy 2.x authoritative relational schema for Phase 1.

Uses portable column types (String(36) UUIDs, UTCDateTime, JSON) so SQLite
(local MVP) and PostgreSQL (production) share the exact same model definitions.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    String,
    Text,
    TypeDecorator,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utc_now() -> datetime:
    """Return current timezone-aware UTC timestamp."""
    return datetime.now(tz=UTC)


def new_uuid() -> str:
    """Return a new UUIDv4 string."""
    return str(uuid.uuid4())


class UTCDateTime(TypeDecorator[datetime]):
    """Stores timezone-aware UTC datetimes reliably on both SQLite and PostgreSQL."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect: Any) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)

    def process_result_value(self, value: datetime | None, dialect: Any) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)


class Base(DeclarativeBase):
    """Declarative base for all MarketPulse models."""


class Source(Base):
    """Configured authentic financial news or regulatory source."""

    __tablename__ = "sources"

    source_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    source_name: Mapped[str] = mapped_column(String(255), nullable=False)
    source_type: Mapped[str] = mapped_column(String(64), nullable=False)
    authority_tier: Mapped[str] = mapped_column(String(32), nullable=False)
    feed_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    website_url: Mapped[str] = mapped_column(Text, nullable=False)
    region: Mapped[str] = mapped_column(String(16), nullable=False)
    language: Mapped[str] = mapped_column(String(8), nullable=False, default="en")
    category: Mapped[str] = mapped_column(String(64), nullable=False)
    access_method: Mapped[str] = mapped_column(String(64), nullable=False)
    content_permissions: Mapped[str] = mapped_column(String(64), nullable=False)
    allow_full_text_fetch: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    default_timezone: Mapped[str] = mapped_column(String(64), nullable=False, default="UTC")
    rate_limit_rps: Mapped[float] = mapped_column(Float, nullable=False, default=0.5)
    authentication_required: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    verification_status: Mapped[str] = mapped_column(String(64), nullable=False)
    reliability_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    last_successful_fetch: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    last_failed_fetch: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at_utc: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False, default=utc_now)
    updated_at_utc: Mapped[datetime] = mapped_column(
        UTCDateTime, nullable=False, default=utc_now, onupdate=utc_now
    )

    articles: Mapped[list[Article]] = relationship(back_populates="source")


class IngestionRun(Base):
    """Audit record for one execution of the ingestion pipeline."""

    __tablename__ = "ingestion_runs"

    run_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    started_at_utc: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False, default=utc_now)
    finished_at_utc: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    trigger_type: Mapped[str] = mapped_column(String(32), nullable=False, default="cli")
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="running")
    sources_attempted: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    sources_succeeded: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    sources_failed: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    items_seen: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    articles_inserted: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    articles_updated: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    duplicates_skipped: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    errors_json: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON, nullable=True)


class Article(Base):
    """Original authentic article metadata and permitted excerpt (no AI outputs mixed in)."""

    __tablename__ = "articles"
    __table_args__ = (
        Index("ix_articles_source_published", "source_id", "published_at_utc"),
        Index("ix_articles_content_hash", "content_hash"),
        Index("ix_articles_title_normalized", "title_normalized"),
        Index("ix_articles_fetched_at_utc", "fetched_at_utc"),
    )

    article_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    source_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("sources.source_id", ondelete="RESTRICT"), nullable=False
    )
    external_guid: Mapped[str | None] = mapped_column(Text, nullable=True)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    title_normalized: Mapped[str] = mapped_column(Text, nullable=False)
    original_url: Mapped[str] = mapped_column(Text, nullable=False)
    canonical_url: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    author: Mapped[str | None] = mapped_column(Text, nullable=True)
    published_at_utc: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    published_at_raw: Mapped[str | None] = mapped_column(Text, nullable=True)
    published_timezone: Mapped[str | None] = mapped_column(String(64), nullable=True)
    timestamp_tz_source: Mapped[str] = mapped_column(String(32), nullable=False, default="missing")
    timestamp_precision: Mapped[str] = mapped_column(String(16), nullable=False, default="missing")
    fetched_at_utc: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False, default=utc_now)
    updated_at_utc: Mapped[datetime] = mapped_column(
        UTCDateTime, nullable=False, default=utc_now, onupdate=utc_now
    )
    content: Mapped[str] = mapped_column(Text, nullable=False, default="")
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    language: Mapped[str] = mapped_column(String(16), nullable=False, default="en")
    content_status: Mapped[str] = mapped_column(String(32), nullable=False)
    access_status: Mapped[str] = mapped_column(String(32), nullable=False, default="ok")
    provenance: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    license_metadata: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    is_duplicate_of: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("articles.article_id", ondelete="SET NULL"), nullable=True
    )
    version_number: Mapped[int] = mapped_column(Integer, nullable=False, default=1)

    source: Mapped[Source] = relationship(back_populates="articles")
    versions: Mapped[list[ArticleVersion]] = relationship(
        back_populates="article", cascade="all, delete-orphan"
    )


class ArticleVersion(Base):
    """Historical snapshot created whenever an existing canonical_url changes content_hash."""

    __tablename__ = "article_versions"
    __table_args__ = (
        UniqueConstraint("article_id", "version_number", name="uq_article_version_number"),
    )

    version_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    article_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("articles.article_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    recorded_at_utc: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False, default=utc_now)

    article: Mapped[Article] = relationship(back_populates="versions")


class ArticleDuplicate(Base):
    """Audit log of exact and near-duplicate detections."""

    __tablename__ = "article_duplicates"

    duplicate_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    article_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("articles.article_id", ondelete="SET NULL"), nullable=True
    )
    canonical_article_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("articles.article_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    duplicate_url: Mapped[str] = mapped_column(Text, nullable=False)
    match_type: Mapped[str] = mapped_column(String(32), nullable=False)
    similarity_score: Mapped[float] = mapped_column(Float, nullable=False)
    detected_at_utc: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False, default=utc_now)


class EmbeddingMetadata(Base):
    """Derived, rebuildable article embedding vectors and model provenance."""

    __tablename__ = "embedding_metadata"
    __table_args__ = (
        UniqueConstraint("article_id", "model_name", name="uq_embedding_article_model"),
        Index("ix_embedding_model_name", "model_name"),
    )

    embedding_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    article_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("articles.article_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    dimension: Mapped[int] = mapped_column(Integer, nullable=False)
    input_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    normalized: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    vector_blob: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    created_at_utc: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False, default=utc_now)


class StoryCluster(Base):
    """Derived story cluster produced by time-constrained HDBSCAN."""

    __tablename__ = "story_clusters"
    __table_args__ = (
        Index("ix_story_clusters_run_id", "clustering_run_id"),
        Index("ix_story_clusters_model_name", "model_name"),
    )

    cluster_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    clustering_run_id: Mapped[str] = mapped_column(String(36), nullable=False)
    cluster_label: Mapped[int] = mapped_column(Integer, nullable=False)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    algorithm: Mapped[str] = mapped_column(String(64), nullable=False)
    representative_article_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("articles.article_id", ondelete="CASCADE"), nullable=False
    )
    representative_title: Mapped[str] = mapped_column(Text, nullable=False)
    article_count: Mapped[int] = mapped_column(Integer, nullable=False)
    source_count: Mapped[int] = mapped_column(Integer, nullable=False)
    earliest_published_utc: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    latest_published_utc: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    mean_cosine_similarity: Mapped[float] = mapped_column(Float, nullable=False)
    params_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    created_at_utc: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False, default=utc_now)

    members: Mapped[list[ClusterArticle]] = relationship(
        back_populates="cluster", cascade="all, delete-orphan"
    )


class ClusterArticle(Base):
    """Membership edge linking a StoryCluster to each member article."""

    __tablename__ = "cluster_articles"
    __table_args__ = (
        UniqueConstraint("cluster_id", "article_id", name="uq_cluster_article"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    cluster_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("story_clusters.cluster_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    article_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("articles.article_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    similarity_to_centroid: Mapped[float] = mapped_column(Float, nullable=False)
    membership_probability: Mapped[float | None] = mapped_column(Float, nullable=True)
    is_representative: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    cluster: Mapped[StoryCluster] = relationship(back_populates="members")


class Sector(Base):
    """Normalized industry or regulatory sector."""

    __tablename__ = "sectors"

    sector_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    sector_name: Mapped[str] = mapped_column(String(128), nullable=False)


class Company(Base):
    """Verified company, regulator, or financial institution record."""

    __tablename__ = "companies"

    company_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    canonical_name: Mapped[str] = mapped_column(String(255), nullable=False)
    entity_type: Mapped[str] = mapped_column(String(32), nullable=False)
    sector_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("sectors.sector_id", ondelete="SET NULL"), nullable=True
    )
    country: Mapped[str | None] = mapped_column(String(16), nullable=True)
    is_public: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)


class CompanyAlias(Base):
    """Verified alias mapping with ambiguity & case-sensitivity controls."""

    __tablename__ = "company_aliases"
    __table_args__ = (
        UniqueConstraint("company_id", "alias", name="uq_company_alias"),
    )

    alias_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    company_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("companies.company_id", ondelete="CASCADE"), nullable=False
    )
    alias: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    case_sensitive: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    is_ambiguous: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)


class Ticker(Base):
    """Verified exchange ticker symbol for a public company."""

    __tablename__ = "tickers"
    __table_args__ = (
        UniqueConstraint("exchange", "symbol", name="uq_exchange_symbol"),
    )

    ticker_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    company_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("companies.company_id", ondelete="CASCADE"), nullable=False
    )
    exchange: Mapped[str] = mapped_column(String(32), nullable=False)
    symbol: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    is_primary: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)


class ArticleEntity(Base):
    """Extracted entity mention linked to an article with exact character evidence span."""

    __tablename__ = "article_entities"
    __table_args__ = (
        Index("ix_article_entities_company", "company_id"),
        Index("ix_article_entities_type", "entity_type"),
    )

    entity_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    article_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("articles.article_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    company_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("companies.company_id", ondelete="SET NULL"), nullable=True
    )
    entity_type: Mapped[str] = mapped_column(String(32), nullable=False)
    entity_text: Mapped[str] = mapped_column(String(255), nullable=False)
    normalized_name: Mapped[str] = mapped_column(String(255), nullable=False)
    ticker_symbol: Mapped[str | None] = mapped_column(String(32), nullable=True)
    exchange: Mapped[str | None] = mapped_column(String(32), nullable=True)
    sector_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    country: Mapped[str | None] = mapped_column(String(64), nullable=True)
    source_field: Mapped[str] = mapped_column(String(16), nullable=False)  # title | content
    start_char: Mapped[int] = mapped_column(Integer, nullable=False)
    end_char: Mapped[int] = mapped_column(Integer, nullable=False)
    evidence_text: Mapped[str] = mapped_column(Text, nullable=False)
    match_method: Mapped[str] = mapped_column(String(32), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    created_at_utc: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False, default=utc_now)


class FinancialEvent(Base):
    """Rule-based article-level financial event classification with evidence span."""

    __tablename__ = "financial_events"
    __table_args__ = (
        Index("ix_financial_events_type", "event_type"),
    )

    event_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    article_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("articles.article_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    event_type: Mapped[str] = mapped_column(String(64), nullable=False)
    source_field: Mapped[str] = mapped_column(String(16), nullable=False)
    start_char: Mapped[int] = mapped_column(Integer, nullable=False)
    end_char: Mapped[int] = mapped_column(Integer, nullable=False)
    evidence_text: Mapped[str] = mapped_column(Text, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    classifier_version: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at_utc: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False, default=utc_now)


class SentimentResult(Base):
    """Derived article-level and entity-aware financial sentiment scores."""

    __tablename__ = "sentiment_results"
    __table_args__ = (
        Index("ix_sentiment_article_model", "article_id", "model_name"),
        Index("ix_sentiment_company_model", "company_id", "model_name"),
        Index("ix_sentiment_scope", "scope"),
    )

    sentiment_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    article_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("articles.article_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    scope: Mapped[str] = mapped_column(String(16), nullable=False)  # article | entity
    company_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("companies.company_id", ondelete="SET NULL"), nullable=True
    )
    sector_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    label: Mapped[str] = mapped_column(String(16), nullable=False)  # positive|neutral|negative
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    score_positive: Mapped[float] = mapped_column(Float, nullable=False)
    score_neutral: Mapped[float] = mapped_column(Float, nullable=False)
    score_negative: Mapped[float] = mapped_column(Float, nullable=False)
    polarity: Mapped[float] = mapped_column(Float, nullable=False)  # p_pos - p_neg in [-1, 1]
    evidence_text: Mapped[str] = mapped_column(Text, nullable=False)
    created_at_utc: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False, default=utc_now)


class DocumentChunk(Base):
    """Derived chunk record linking Qdrant vector IDs back to authoritative articles."""

    __tablename__ = "document_chunks"
    __table_args__ = (
        UniqueConstraint("article_id", "strategy", "chunk_index", name="uq_chunk_article_strat"),
        Index("ix_document_chunks_strategy", "strategy"),
    )

    chunk_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    article_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("articles.article_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    strategy: Mapped[str] = mapped_column(String(64), nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    char_start: Mapped[int] = mapped_column(Integer, nullable=False)
    char_end: Mapped[int] = mapped_column(Integer, nullable=False)
    token_estimate: Mapped[int] = mapped_column(Integer, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    embedding_model: Mapped[str] = mapped_column(String(128), nullable=False)
    created_at_utc: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False, default=utc_now)


class RetrievalLog(Base):
    """Audit trail of RAG queries, retrieval mode, latency, and citation verification."""

    __tablename__ = "retrieval_logs"

    log_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    mode: Mapped[str] = mapped_column(String(32), nullable=False)  # dense | bm25 | hybrid_rrf
    top_k: Mapped[int] = mapped_column(Integer, nullable=False)
    filters_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    retrieved_article_ids: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    abstained: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    llm_provider: Mapped[str | None] = mapped_column(String(64), nullable=True)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False)
    created_at_utc: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False, default=utc_now)


class GeneratedDigest(Base):
    """Saved daily/weekly intelligence digests, kept separate from raw articles."""

    __tablename__ = "generated_digests"

    digest_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    digest_type: Mapped[str] = mapped_column(String(32), nullable=False, default="daily")
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    markdown_content: Mapped[str] = mapped_column(Text, nullable=False)
    sentiment_model: Mapped[str] = mapped_column(String(128), nullable=False)
    article_count_snapshot: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at_utc: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False, default=utc_now)
