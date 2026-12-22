"""Derived Qdrant vector index + BM25 lexical index + Hybrid RRF retriever."""

from __future__ import annotations

import re
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    PointStruct,
    Range,
    VectorParams,
)
from rank_bm25 import BM25Okapi
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.database.models import Article, ArticleEntity, DocumentChunk, Source, utc_now
from app.embeddings.encoder import EncoderBackend
from app.rag.chunking import chunk_article
from app.rag.hybrid import reciprocal_rank_fusion
from app.rag.prompts import EvidenceChunk

COLLECTION_NAME = "marketpulse_chunks"
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _bm25_tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass(frozen=True)
class IndexBuildStats:
    articles_indexed: int
    chunks_indexed: int
    strategy: str
    embedding_model: str
    qdrant_path: str
    elapsed_seconds: float


@dataclass(frozen=True)
class RetrievalFilters:
    source_ids: list[str] | None = None
    company_ids: list[str] | None = None
    sectors: list[str] | None = None
    authority_tier: str | None = None
    date_from: str | None = None  # ISO-8601 UTC date or datetime
    date_to: str | None = None


def _iso_to_epoch(val: str | None, *, end_of_day: bool = False) -> float | None:
    if not val:
        return None
    raw = val.strip()
    if len(raw) == 10:
        raw = f"{raw}T23:59:59+00:00" if end_of_day else f"{raw}T00:00:00+00:00"
    dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    return dt.timestamp()


def _load_company_tags(session: Session) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    comp_map: dict[str, set[str]] = defaultdict(set)
    sec_map: dict[str, set[str]] = defaultdict(set)
    rows = session.execute(
        select(ArticleEntity.article_id, ArticleEntity.company_id, ArticleEntity.sector_id).where(
            ArticleEntity.company_id.is_not(None)
        )
    ).all()
    for aid, cid, sid in rows:
        if cid:
            comp_map[aid].add(cid)
        if sid:
            sec_map[aid].add(sid)
    return (
        {k: sorted(v) for k, v in comp_map.items()},
        {k: sorted(v) for k, v in sec_map.items()},
    )


def build_qdrant_index(
    session: Session,
    encoder: EncoderBackend,
    qdrant_path: Path,
    *,
    strategy: str = "title_plus_fixed",
    chunk_size: int = 600,
    overlap: int = 100,
    batch_size: int = 32,
) -> IndexBuildStats:
    """Chunk all authoritative articles, persist document_chunks, and rebuild local Qdrant."""
    t0 = time.perf_counter()
    articles = session.execute(
        select(Article, Source.source_name, Source.authority_tier)
        .join(Source, Source.source_id == Article.source_id)
        .order_by(Article.fetched_at_utc, Article.article_id)
    ).all()
    comp_tags, sec_tags = _load_company_tags(session)

    session.execute(delete(DocumentChunk).where(DocumentChunk.strategy == strategy))
    session.commit()

    now = utc_now()
    chunk_rows: list[DocumentChunk] = []
    payloads: list[dict[str, object]] = []
    texts: list[str] = []

    for art, source_name, authority_tier in articles:
        drafts = chunk_article(
            art.title, art.content, strategy=strategy, chunk_size=chunk_size, overlap=overlap
        )
        pub_iso = art.published_at_utc.isoformat() if art.published_at_utc else None
        pub_epoch = art.published_at_utc.timestamp() if art.published_at_utc else None
        for d in drafts:
            row = DocumentChunk(
                article_id=art.article_id,
                chunk_index=d.chunk_index,
                strategy=strategy,
                text=d.text,
                char_start=d.char_start,
                char_end=d.char_end,
                token_estimate=d.token_estimate,
                content_hash=d.content_hash,
                embedding_model=encoder.model_name,
                created_at_utc=now,
            )
            session.add(row)
            session.flush()
            chunk_rows.append(row)
            texts.append(d.text)
            payloads.append(
                {
                    "chunk_id": row.chunk_id,
                    "article_id": art.article_id,
                    "source_id": art.source_id,
                    "title": art.title,
                    "publisher": source_name,
                    "authority_tier": authority_tier,
                    "published_at_utc": pub_iso,
                    "published_epoch": pub_epoch,
                    "timestamp_precision": art.timestamp_precision,
                    "original_url": art.original_url,
                    "content_status": art.content_status,
                    "company_ids": comp_tags.get(art.article_id, []),
                    "sector_ids": sec_tags.get(art.article_id, []),
                    "strategy": strategy,
                    "text": d.text,
                }
            )
    session.commit()

    qdrant_path.mkdir(parents=True, exist_ok=True)
    client = QdrantClient(path=str(qdrant_path))
    try:
        vectors = encoder.encode(texts, batch_size=batch_size) if texts else np.zeros((0, 384))
        dim = int(vectors.shape[1]) if vectors.ndim == 2 and vectors.shape[1] > 0 else 384

        if client.collection_exists(COLLECTION_NAME):
            client.delete_collection(COLLECTION_NAME)
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )

        points = [
            PointStruct(
                id=row.chunk_id,
                vector=vec.tolist(),
                payload=payload,
            )
            for row, vec, payload in zip(chunk_rows, vectors, payloads, strict=True)
        ]
        # Upsert in modest batches
        for start in range(0, len(points), 128):
            client.upsert(collection_name=COLLECTION_NAME, points=points[start : start + 128])
    finally:
        client.close()

    elapsed = round(time.perf_counter() - t0, 3)
    return IndexBuildStats(
        articles_indexed=len(articles),
        chunks_indexed=len(chunk_rows),
        strategy=strategy,
        embedding_model=encoder.model_name,
        qdrant_path=str(qdrant_path),
        elapsed_seconds=elapsed,
    )


def _to_qdrant_filter(filters: RetrievalFilters | None) -> Filter | None:
    if filters is None:
        return None
    must: list[FieldCondition] = []
    if filters.source_ids:
        must.append(FieldCondition(key="source_id", match=MatchAny(any=filters.source_ids)))
    if filters.company_ids:
        must.append(FieldCondition(key="company_ids", match=MatchAny(any=filters.company_ids)))
    if filters.sectors:
        must.append(FieldCondition(key="sector_ids", match=MatchAny(any=filters.sectors)))
    if filters.authority_tier:
        must.append(
            FieldCondition(key="authority_tier", match=MatchAny(any=[filters.authority_tier]))
        )
    gte = _iso_to_epoch(filters.date_from, end_of_day=False)
    lte = _iso_to_epoch(filters.date_to, end_of_day=True)
    if gte is not None or lte is not None:
        must.append(FieldCondition(key="published_epoch", range=Range(gte=gte, lte=lte)))
    return Filter(must=must) if must else None


def _matches_filters_payload(payload: dict[str, object], filters: RetrievalFilters | None) -> bool:
    if filters is None:
        return True
    if filters.source_ids and payload.get("source_id") not in filters.source_ids:
        return False
    if filters.authority_tier and payload.get("authority_tier") != filters.authority_tier:
        return False
    if filters.company_ids:
        cids = set(payload.get("company_ids") or [])  # type: ignore[arg-type]
        if not cids.intersection(filters.company_ids):
            return False
    if filters.sectors:
        sids = set(payload.get("sector_ids") or [])  # type: ignore[arg-type]
        if not sids.intersection(filters.sectors):
            return False
    gte = _iso_to_epoch(filters.date_from, end_of_day=False)
    lte = _iso_to_epoch(filters.date_to, end_of_day=True)
    epoch = payload.get("published_epoch")
    if (gte is not None or lte is not None) and epoch is None:
        return False
    if gte is not None and float(epoch) < gte:  # type: ignore[arg-type]
        return False
    if lte is not None and float(epoch) > lte:  # type: ignore[arg-type]
        return False
    return True


def _payload_to_evidence(
    payload: dict[str, object], *, rank: int, score: float
) -> EvidenceChunk:
    return EvidenceChunk(
        citation_index=rank,
        article_id=str(payload["article_id"]),
        chunk_id=str(payload["chunk_id"]),
        title=str(payload["title"]),
        publisher=str(payload["publisher"]),
        authority_tier=str(payload["authority_tier"]),
        published_at_utc=(
            str(payload["published_at_utc"]) if payload.get("published_at_utc") else None
        ),
        timestamp_precision=str(payload["timestamp_precision"]),
        original_url=str(payload["original_url"]),
        content_status=str(payload["content_status"]),
        text=str(payload["text"]),
        score=round(float(score), 4),
    )


class HybridRetriever:
    """Supports `dense` (Qdrant), `bm25`, and `hybrid_rrf` retrieval with metadata filters."""

    def __init__(self, qdrant_path: Path, encoder: EncoderBackend) -> None:
        self.qdrant_path = qdrant_path
        self.encoder = encoder
        self._client = QdrantClient(path=str(qdrant_path))
        self._bm25_payloads: list[dict[str, object]] = []
        self._bm25: BM25Okapi | None = None

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> HybridRetriever:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def _ensure_bm25(self) -> None:
        if self._bm25 is not None:
            return
        all_payloads: list[dict[str, object]] = []
        offset = None
        while True:
            points, offset = self._client.scroll(
                collection_name=COLLECTION_NAME,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for pt in points:
                if pt.payload:
                    all_payloads.append(dict(pt.payload))
            if offset is None:
                break
        self._bm25_payloads = all_payloads
        corpus = [_bm25_tokens(str(p.get("text", ""))) for p in all_payloads]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def retrieve(
        self,
        question: str,
        *,
        mode: str = "hybrid_rrf",
        top_k: int = 5,
        candidate_k: int = 25,
        filters: RetrievalFilters | None = None,
    ) -> list[EvidenceChunk]:
        if mode == "dense":
            return self._search_dense(question, top_k=top_k, filters=filters)
        if mode == "bm25":
            return self._search_bm25(question, top_k=top_k, filters=filters)
        if mode == "hybrid_rrf":
            dense_hits = self._search_dense(question, top_k=candidate_k, filters=filters)
            bm25_hits = self._search_bm25(question, top_k=candidate_k, filters=filters)
            by_chunk = {h.chunk_id: h for h in dense_hits}
            for h in bm25_hits:
                by_chunk.setdefault(h.chunk_id, h)
            fused = reciprocal_rank_fusion(
                [[h.chunk_id for h in dense_hits], [h.chunk_id for h in bm25_hits]],
                rrf_k=60,
                top_n=top_k,
            )
            out: list[EvidenceChunk] = []
            for rank, (cid, rrf_score) in enumerate(fused, start=1):
                src = by_chunk[cid]
                out.append(
                    EvidenceChunk(
                        citation_index=rank,
                        article_id=src.article_id,
                        chunk_id=src.chunk_id,
                        title=src.title,
                        publisher=src.publisher,
                        authority_tier=src.authority_tier,
                        published_at_utc=src.published_at_utc,
                        timestamp_precision=src.timestamp_precision,
                        original_url=src.original_url,
                        content_status=src.content_status,
                        text=src.text,
                        score=rrf_score,
                    )
                )
            return out
        raise ValueError(f"Unsupported retrieval mode: {mode!r}")

    def _search_dense(
        self, question: str, *, top_k: int, filters: RetrievalFilters | None
    ) -> list[EvidenceChunk]:
        if not self._client.collection_exists(COLLECTION_NAME):
            return []
        vec = self.encoder.encode([question], batch_size=1)[0].tolist()
        q_filter = _to_qdrant_filter(filters)
        resp = self._client.query_points(
            collection_name=COLLECTION_NAME,
            query=vec,
            query_filter=q_filter,
            limit=top_k,
            with_payload=True,
        )
        return [
            _payload_to_evidence(dict(pt.payload or {}), rank=idx, score=float(pt.score))
            for idx, pt in enumerate(resp.points, start=1)
            if pt.payload
        ]

    def _search_bm25(
        self, question: str, *, top_k: int, filters: RetrievalFilters | None
    ) -> list[EvidenceChunk]:
        self._ensure_bm25()
        if self._bm25 is None or not self._bm25_payloads:
            return []
        q_tokens = _bm25_tokens(question)
        if not q_tokens:
            return []
        scores = self._bm25.get_scores(q_tokens)
        ranked_indices = np.argsort(scores)[::-1]
        out: list[EvidenceChunk] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score <= 0.0:
                break
            payload = self._bm25_payloads[int(idx)]
            if not _matches_filters_payload(payload, filters):
                continue
            out.append(_payload_to_evidence(payload, rank=len(out) + 1, score=score))
            if len(out) >= top_k:
                break
        return out
