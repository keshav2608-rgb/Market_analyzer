"""Reproducible Phase 7, 8, and 10 ablation runner (isolated in-memory Qdrant)."""

from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from rank_bm25 import BM25Okapi
from sqlalchemy import select

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.core.config import get_settings  # noqa: E402
from app.database.models import Article, Source  # noqa: E402
from app.database.session import create_db_engine, create_session_factory  # noqa: E402
from app.embeddings.encoder import SentenceTransformerEncoder  # noqa: E402
from app.evaluation.metrics import (  # noqa: E402
    QueryEvalResult,
    aggregate_metrics,
    compute_retrieval_metrics,
)
from app.evaluation.runner import load_benchmark_jsonl  # noqa: E402
from app.rag.chunking import chunk_article  # noqa: E402
from app.rag.hybrid import reciprocal_rank_fusion  # noqa: E402
from app.rag.prompts import EvidenceChunk  # noqa: E402
from app.rag.retriever import _bm25_tokens  # noqa: E402
from app.reranking.reranker import (  # noqa: E402
    CrossEncoderReranker,
    compress_evidence_sentences,
    compute_source_diversity,
    estimate_context_tokens,
    mmr_rerank,
)


def _load_articles():
    settings = get_settings()
    engine = create_db_engine(settings.database_url)
    session_factory = create_session_factory(engine)
    try:
        with session_factory() as session:
            return session.execute(
                select(Article, Source.source_name, Source.authority_tier)
                .join(Source, Source.source_id == Article.source_id)
                .order_by(Article.fetched_at_utc, Article.article_id)
            ).all()
    finally:
        engine.dispose()


def _build_inmem_index(articles, encoder: SentenceTransformerEncoder, strategy: str, chunk_size: int, overlap: int):
    t0 = time.perf_counter()
    chunks: list[dict[str, object]] = []
    texts: list[str] = []
    for art, pub, tier in articles:
        drafts = chunk_article(
            art.title, art.content, strategy=strategy, chunk_size=chunk_size, overlap=overlap
        )
        for d in drafts:
            cid = f"{art.article_id}:{d.chunk_index}"
            chunks.append(
                {
                    "chunk_id": cid,
                    "article_id": art.article_id,
                    "title": art.title,
                    "publisher": pub,
                    "authority_tier": tier,
                    "published_at_utc": art.published_at_utc.isoformat() if art.published_at_utc else None,
                    "timestamp_precision": art.timestamp_precision,
                    "original_url": art.original_url,
                    "content_status": art.content_status,
                    "text": d.parent_text or d.text,  # return parent context if parent_child
                    "index_text": d.text,
                }
            )
            texts.append(d.text)

    vectors = encoder.encode(texts, batch_size=32)
    dim = int(vectors.shape[1])
    client = QdrantClient(location=":memory:")
    client.create_collection(
        collection_name="exp",
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )
    # Qdrant requires UUID or int IDs
    points = [
        PointStruct(id=i, vector=vec.tolist(), payload=chunks[i])
        for i, vec in enumerate(vectors)
    ]
    for start in range(0, len(points), 128):
        client.upsert(collection_name="exp", points=points[start : start + 128])
    bm25 = BM25Okapi([_bm25_tokens(t) for t in texts])
    build_s = round(time.perf_counter() - t0, 3)
    vec_bytes = int(vectors.nbytes)
    return client, bm25, chunks, vectors, build_s, vec_bytes


def _to_ev(payload: dict[str, object], rank: int, score: float) -> EvidenceChunk:
    return EvidenceChunk(
        citation_index=rank,
        article_id=str(payload["article_id"]),
        chunk_id=str(payload["chunk_id"]),
        title=str(payload["title"]),
        publisher=str(payload["publisher"]),
        authority_tier=str(payload["authority_tier"]),
        published_at_utc=str(payload["published_at_utc"]) if payload.get("published_at_utc") else None,
        timestamp_precision=str(payload["timestamp_precision"]),
        original_url=str(payload["original_url"]),
        content_status=str(payload["content_status"]),
        text=str(payload["text"]),
        score=round(float(score), 4),
    )


def _eval_index(
    questions: list[dict[str, object]],
    client: QdrantClient,
    bm25: BM25Okapi,
    chunks: list[dict[str, object]],
    vectors: np.ndarray,
    encoder: SentenceTransformerEncoder,
    *,
    mode: str,
    top_k: int = 5,
    candidate_k: int = 20,
    reranker: CrossEncoderReranker | None = None,
    use_mmr: bool = False,
    compress_max_chars: int | None = None,
) -> dict[str, object]:
    # Pre-encode questions once per model? Encode inside loop to measure true query latency
    per_q: list[QueryEvalResult] = []
    diversities: list[float] = []
    ctx_tokens: list[int] = []
    chunk_idx_by_id = {str(c["chunk_id"]): i for i, c in enumerate(chunks)}

    for q in questions:
        qid = str(q["question_id"])
        qtext = str(q["question"])
        qtype = str(q.get("question_type", "general"))
        answerable = bool(q.get("answerable", True))
        relevant_ids = [str(x) for x in (q.get("relevant_article_ids") or [])]

        t0 = time.perf_counter()
        qvec = encoder.encode([qtext], batch_size=1)[0]

        if mode == "dense":
            resp = client.query_points("exp", query=qvec.tolist(), limit=top_k, with_payload=True)
            hits = [_to_ev(dict(pt.payload or {}), i, float(pt.score)) for i, pt in enumerate(resp.points, 1)]
        elif mode == "bm25":
            scores = bm25.get_scores(_bm25_tokens(qtext))
            order = np.argsort(scores)[::-1][:top_k]
            hits = [_to_ev(chunks[int(i)], r, float(scores[int(i)])) for r, i in enumerate(order, 1) if scores[int(i)] > 0]
        else:
            d_resp = client.query_points("exp", query=qvec.tolist(), limit=candidate_k, with_payload=True)
            d_hits = [_to_ev(dict(pt.payload or {}), i, float(pt.score)) for i, pt in enumerate(d_resp.points, 1)]
            b_scores = bm25.get_scores(_bm25_tokens(qtext))
            b_order = np.argsort(b_scores)[::-1][:candidate_k]
            b_hits = [_to_ev(chunks[int(i)], r, float(b_scores[int(i)])) for r, i in enumerate(b_order, 1) if b_scores[int(i)] > 0]
            by_cid = {h.chunk_id: h for h in d_hits}
            for h in b_hits:
                by_cid.setdefault(h.chunk_id, h)
            pool_k = candidate_k if (reranker is not None or use_mmr) else top_k
            fused = reciprocal_rank_fusion(
                [[h.chunk_id for h in d_hits], [h.chunk_id for h in b_hits]],
                rrf_k=60,
                top_n=pool_k,
            )
            hits = [replace(by_cid[cid], citation_index=r, score=s) for r, (cid, s) in enumerate(fused, 1)]

            if reranker is not None:
                hits = reranker.rerank(qtext, hits, top_k=top_k)
            elif use_mmr and hits:
                cand_vecs = np.vstack([vectors[chunk_idx_by_id[h.chunk_id]] for h in hits])
                hits = mmr_rerank(hits, qvec, cand_vecs, top_k=top_k, lambda_mult=0.7)

        if compress_max_chars is not None:
            hits = compress_evidence_sentences(qtext, hits, max_chars_per_chunk=compress_max_chars)

        lat_ms = (time.perf_counter() - t0) * 1000.0
        hit_ids = [h.article_id for h in hits]
        diversities.append(compute_source_diversity(hits))
        ctx_tokens.append(estimate_context_tokens(hits))

        if answerable and relevant_ids:
            rec, prec, mrr, ndcg = compute_retrieval_metrics(hit_ids, relevant_ids, k=top_k)
            per_q.append(QueryEvalResult(qid, qtype, True, rec, prec, mrr, ndcg, hit_ids, lat_ms))
        else:
            per_q.append(QueryEvalResult(qid, qtype, False, None, None, None, None, hit_ids, lat_ms))

    agg = aggregate_metrics(per_q)
    agg["mean_source_diversity"] = round(sum(diversities) / max(len(diversities), 1), 4)
    agg["mean_context_tokens"] = round(sum(ctx_tokens) / max(len(ctx_tokens), 1), 1)
    return agg


def main() -> None:
    dataset_path = ROOT / "data" / "evaluation" / "benchmark_v1.jsonl"
    questions = load_benchmark_jsonl(dataset_path, split="test")
    articles = _load_articles()
    print(f"Loaded {len(articles)} authentic articles and {len(questions)} frozen test questions.")

    ts = datetime.now(tz=UTC).isoformat()
    records: list[dict[str, object]] = []

    minilm = SentenceTransformerEncoder("sentence-transformers/all-MiniLM-L6-v2", device="cpu")

    # ---- Phase 7: Chunking Experiments ----
    chunk_configs = [
        ("full_article", 0, 0),
        ("title_plus_fixed", 600, 100),
        ("title_plus_fixed", 300, 60),
        ("sentence", 450, 0),
        ("recursive", 400, 0),
        ("parent_child", 320, 0),
    ]
    print("\n=== PHASE 7: CHUNKING ABLATIONS (MiniLM, frozen test 30Q) ===")
    base_pack = None
    for strat, csize, ov in chunk_configs:
        client, bm25, chunks, vectors, build_s, vec_bytes = _build_inmem_index(
            articles, minilm, strat, csize, ov
        )
        try:
            for mode in ("dense", "hybrid_rrf"):
                metrics = _eval_index(
                    questions, client, bm25, chunks, vectors, minilm, mode=mode, top_k=5
                )
                row = {
                    "timestamp_utc": ts,
                    "phase": "phase7_chunking",
                    "experiment_id": f"P7-{strat}-{csize}-{ov}-{mode}",
                    "embedding_model": minilm.model_name,
                    "strategy": strat,
                    "chunk_size": csize,
                    "overlap": ov,
                    "mode": mode,
                    "n_chunks": len(chunks),
                    "index_build_s": build_s,
                    "vector_bytes": vec_bytes,
                    "metrics": metrics,
                }
                records.append(row)
                print(
                    f"  {row['experiment_id']:<42} chunks={len(chunks):<4} "
                    f"R@5={metrics['recall_at_k']:.4f} MRR={metrics['mrr']:.4f} "
                    f"nDCG@5={metrics['ndcg_at_k']:.4f} tok={metrics['mean_context_tokens']}"
                )
            if strat == "title_plus_fixed" and csize == 600:
                base_pack = (client, bm25, chunks, vectors, build_s, vec_bytes)
            else:
                client.close()
        except Exception:
            client.close()
            raise

    # ---- Phase 10: Reranking & Compression (on base MiniLM 600/100 index) ----
    print("\n=== PHASE 10: RERANKING & COMPRESSION (MiniLM 600/100, frozen test 30Q) ===")
    assert base_pack is not None
    client, bm25, chunks, vectors, build_s, vec_bytes = base_pack
    ce = CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
    p10_configs = [
        ("hybrid_rrf_baseline", None, False, None),
        ("hybrid_rrf_mmr_0.7", None, True, None),
        ("hybrid_rrf_cross_encoder", ce, False, None),
        ("hybrid_rrf_ce_compressed_360", ce, False, 360),
    ]
    try:
        for name, rr, use_mmr, comp in p10_configs:
            metrics = _eval_index(
                questions,
                client,
                bm25,
                chunks,
                vectors,
                minilm,
                mode="hybrid_rrf",
                top_k=5,
                candidate_k=20,
                reranker=rr,
                use_mmr=use_mmr,
                compress_max_chars=comp,
            )
            row = {
                "timestamp_utc": ts,
                "phase": "phase10_reranking",
                "experiment_id": f"P10-{name}",
                "embedding_model": minilm.model_name,
                "strategy": "title_plus_fixed",
                "chunk_size": 600,
                "overlap": 100,
                "mode": name,
                "n_chunks": len(chunks),
                "index_build_s": build_s,
                "vector_bytes": vec_bytes,
                "metrics": metrics,
            }
            records.append(row)
            print(
                f"  {row['experiment_id']:<34} R@5={metrics['recall_at_k']:.4f} "
                f"MRR={metrics['mrr']:.4f} nDCG@5={metrics['ndcg_at_k']:.4f} "
                f"div={metrics['mean_source_diversity']:.4f} tok={metrics['mean_context_tokens']} "
                f"P50={metrics['latency_p50_ms']}ms"
            )
    finally:
        client.close()

    # ---- Phase 8: Embedding Model Benchmark (title_plus_fixed 600/100) ----
    print("\n=== PHASE 8: EMBEDDING MODEL BENCHMARKS (600/100, frozen test 30Q) ===")
    bge = SentenceTransformerEncoder("BAAI/bge-small-en-v1.5", device="cpu")
    for enc in (minilm, bge):
        c, b, ch, vecs, bs, vb = _build_inmem_index(articles, enc, "title_plus_fixed", 600, 100)
        try:
            for mode in ("dense", "hybrid_rrf"):
                metrics = _eval_index(questions, c, b, ch, vecs, enc, mode=mode, top_k=5)
                row = {
                    "timestamp_utc": ts,
                    "phase": "phase8_embeddings",
                    "experiment_id": f"P8-{enc.model_name.split('/')[-1]}-{mode}",
                    "embedding_model": enc.model_name,
                    "strategy": "title_plus_fixed",
                    "chunk_size": 600,
                    "overlap": 100,
                    "mode": mode,
                    "n_chunks": len(ch),
                    "index_build_s": bs,
                    "vector_bytes": vb,
                    "metrics": metrics,
                }
                records.append(row)
                print(
                    f"  {row['experiment_id']:<34} build={bs}s bytes={vb} "
                    f"R@5={metrics['recall_at_k']:.4f} MRR={metrics['mrr']:.4f} "
                    f"nDCG@5={metrics['ndcg_at_k']:.4f} P50={metrics['latency_p50_ms']}ms"
                )
        finally:
            c.close()

    out_path = ROOT / "experiments" / "registry.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")
    print(f"\nWrote {len(records)} experiment rows to {out_path}")


if __name__ == "__main__":
    main()
