"""Incremental persistence of derived float32 embeddings in the relational DB."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database.models import Article, EmbeddingMetadata, utc_now
from app.embeddings.encoder import EncoderBackend, build_article_text, compute_input_hash


@dataclass(frozen=True)
class EmbeddingRunStats:
    model_name: str
    total_articles: int
    embedded_new: int
    skipped_cached: int
    dimension: int
    elapsed_seconds: float
    vector_memory_kb: float


def encode_vector(vec: np.ndarray) -> bytes:
    """Serialize a 1-D float32 numpy vector to raw little-endian bytes."""
    return np.asarray(vec, dtype=np.float32).tobytes()


def decode_vector(blob: bytes, dimension: int) -> np.ndarray:
    """Deserialize raw float32 bytes back into a 1-D numpy vector."""
    arr = np.frombuffer(blob, dtype=np.float32)
    if arr.size != dimension:
        raise ValueError(f"Expected vector dim {dimension}, got {arr.size}")
    return arr.copy()


def embed_articles_incremental(
    session: Session,
    encoder: EncoderBackend,
    *,
    batch_size: int = 32,
    force: bool = False,
) -> EmbeddingRunStats:
    """Compute and store embeddings only for articles missing or changed for model_name."""
    t0 = time.perf_counter()
    articles = list(
        session.execute(select(Article).order_by(Article.fetched_at_utc, Article.article_id))
        .scalars()
        .all()
    )
    existing_rows = list(
        session.execute(
            select(EmbeddingMetadata).where(EmbeddingMetadata.model_name == encoder.model_name)
        )
        .scalars()
        .all()
    )
    existing_by_article = {row.article_id: row for row in existing_rows}

    to_embed: list[tuple[Article, str, str]] = []
    skipped = 0
    for art in articles:
        text = build_article_text(art.title, art.content)
        input_hash = compute_input_hash(text)
        cached = existing_by_article.get(art.article_id)
        if not force and cached is not None and cached.input_hash == input_hash:
            skipped += 1
            continue
        to_embed.append((art, text, input_hash))

    dim = existing_rows[0].dimension if existing_rows else 0
    if to_embed:
        vectors = encoder.encode([item[1] for item in to_embed], batch_size=batch_size)
        dim = int(vectors.shape[1]) if vectors.ndim == 2 else 0
        now = utc_now()
        for (art, _text, input_hash), vec in zip(to_embed, vectors, strict=True):
            blob = encode_vector(vec)
            cached = existing_by_article.get(art.article_id)
            if cached is None:
                session.add(
                    EmbeddingMetadata(
                        article_id=art.article_id,
                        model_name=encoder.model_name,
                        dimension=dim,
                        input_hash=input_hash,
                        normalized=True,
                        vector_blob=blob,
                        created_at_utc=now,
                    )
                )
            else:
                cached.dimension = dim
                cached.input_hash = input_hash
                cached.vector_blob = blob
                cached.created_at_utc = now
        session.commit()

    elapsed = round(time.perf_counter() - t0, 3)
    mem_kb = round((len(articles) * dim * 4) / 1024.0, 2)
    return EmbeddingRunStats(
        model_name=encoder.model_name,
        total_articles=len(articles),
        embedded_new=len(to_embed),
        skipped_cached=skipped,
        dimension=dim,
        elapsed_seconds=elapsed,
        vector_memory_kb=mem_kb,
    )


def load_article_embeddings(
    session: Session, model_name: str
) -> tuple[list[Article], np.ndarray]:
    """Load articles and their stored L2-normalized embedding matrix for model_name."""
    rows = session.execute(
        select(Article, EmbeddingMetadata)
        .join(EmbeddingMetadata, EmbeddingMetadata.article_id == Article.article_id)
        .where(EmbeddingMetadata.model_name == model_name)
        .order_by(Article.published_at_utc.asc().nullslast(), Article.article_id.asc())
    ).all()
    if not rows:
        return [], np.zeros((0, 0), dtype=np.float32)

    articles: list[Article] = []
    vectors: list[np.ndarray] = []
    dim = rows[0][1].dimension
    for art, emb in rows:
        articles.append(art)
        vectors.append(decode_vector(emb.vector_blob, dim))
    return articles, np.vstack(vectors).astype(np.float32, copy=False)
