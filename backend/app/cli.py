"""Command-line interface for MarketPulse Phase 1 ingestion."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict

from sqlalchemy import func, select

from app.clustering.duplicates import find_semantic_pairs
from app.clustering.engine import cluster_articles_hdbscan, persist_clusters
from app.clustering.evaluation import compare_labelings_ari, measure_subsample_stability
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.database.models import (
    Article,
    ArticleDuplicate,
    ArticleEntity,
    ArticleVersion,
    EmbeddingMetadata,
    FinancialEvent,
    GeneratedDigest,
    IngestionRun,
    Source,
    StoryCluster,
)
from app.database.session import create_db_engine, create_session_factory
from app.digest.generator import generate_daily_digest
from app.embeddings.encoder import SentenceTransformerEncoder, TfidfBaselineEncoder
from app.embeddings.store import embed_articles_incremental, load_article_embeddings
from app.entities.extractor import FinancialEntityExtractor, load_spacy_model
from app.entities.pipeline import run_entity_extraction
from app.entities.registry import load_entity_registry
from app.evaluation.runner import run_generation_benchmark, run_retrieval_benchmark
from app.ingestion.fetcher import SafeFeedFetcher
from app.ingestion.pipeline import run_ingestion
from app.ingestion.registry import load_source_registry
from app.rag.pipeline import answer_question, build_llm_client
from app.rag.retriever import HybridRetriever, build_qdrant_index
from app.sentiment.analyzers import FinBertAnalyzer, LexiconBaselineAnalyzer
from app.sentiment.pipeline import (
    compare_sentiment_models,
    run_sentiment_analysis,
    summarize_sentiment,
)


def _cmd_sources(args: argparse.Namespace) -> int:
    settings = get_settings()
    registry = load_source_registry(settings.sources_config_path)
    for src in registry.sources:
        if args.enabled_only and not src.enabled:
            continue
        state = "ENABLED " if src.enabled else "DISABLED"
        print(
            f"[{state}] {src.source_id:<24} {src.region:<6} {src.authority_tier:<19} "
            f"{src.verification_status:<28} {src.source_name}"
        )
    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    settings = get_settings()
    configure_logging(settings.log_level)
    registry = load_source_registry(settings.sources_config_path)

    engine = create_db_engine(settings.database_url)
    session_factory = create_session_factory(engine)
    try:
        with (
            session_factory() as session,
            SafeFeedFetcher(
                timeout_seconds=settings.request_timeout_seconds,
                max_retries=settings.max_retries,
                backoff_base_seconds=settings.backoff_base_seconds,
                max_response_bytes=settings.max_response_bytes,
                max_redirects=settings.max_redirects,
            ) as fetcher,
        ):
            report = run_ingestion(
                session=session,
                registry=registry,
                settings=settings,
                fetcher=fetcher,
                source_ids=args.source or None,
                trigger_type="cli",
            )
    finally:
        engine.dispose()

    print(json.dumps(asdict(report), indent=2, default=str))
    return 0 if report.status in {"completed", "partial_failure"} else 1


def _cmd_status(_args: argparse.Namespace) -> int:
    settings = get_settings()
    engine = create_db_engine(settings.database_url)
    session_factory = create_session_factory(engine)
    try:
        with session_factory() as session:
            total_articles = session.scalar(select(func.count(Article.article_id))) or 0
            total_sources = session.scalar(select(func.count(Source.source_id))) or 0
            total_dups = session.scalar(select(func.count(ArticleDuplicate.duplicate_id))) or 0
            total_versions = session.scalar(select(func.count(ArticleVersion.version_id))) or 0
            missing_pub = (
                session.scalar(
                    select(func.count(Article.article_id)).where(Article.published_at_utc.is_(None))
                )
                or 0
            )
            by_tier = dict(
                session.execute(
                    select(Source.authority_tier, func.count(Article.article_id))
                    .join(Article, Article.source_id == Source.source_id)
                    .group_by(Source.authority_tier)
                ).all()
            )
            last_run = session.execute(
                select(IngestionRun).order_by(IngestionRun.started_at_utc.desc()).limit(1)
            ).scalar_one_or_none()

            summary = {
                "database_url": settings.database_url,
                "sources_registered": total_sources,
                "articles_stored": total_articles,
                "articles_by_authority_tier": by_tier,
                "articles_missing_published_at": missing_pub,
                "duplicate_events_logged": total_dups,
                "article_versions_logged": total_versions,
                "last_run": (
                    {
                        "run_id": last_run.run_id,
                        "status": last_run.status,
                        "started_at_utc": last_run.started_at_utc.isoformat(),
                        "sources_succeeded": last_run.sources_succeeded,
                        "sources_failed": last_run.sources_failed,
                        "items_seen": last_run.items_seen,
                        "articles_inserted": last_run.articles_inserted,
                        "articles_updated": last_run.articles_updated,
                        "duplicates_skipped": last_run.duplicates_skipped,
                    }
                    if last_run
                    else None
                ),
            }
            print(json.dumps(summary, indent=2))
    finally:
        engine.dispose()
    return 0


def _cmd_embed(args: argparse.Namespace) -> int:
    settings = get_settings()
    engine = create_db_engine(settings.database_url)
    session_factory = create_session_factory(engine)
    try:
        if args.backend == "tfidf":
            encoder = TfidfBaselineEncoder(max_features=args.max_features)
            force = True  # TF-IDF vocab depends on full corpus
        else:
            encoder = SentenceTransformerEncoder(model_name=args.model, device="cpu")
            force = bool(args.force)

        with session_factory() as session:
            stats = embed_articles_incremental(
                session, encoder, batch_size=args.batch_size, force=force
            )
    finally:
        engine.dispose()

    print(json.dumps(asdict(stats), indent=2))
    return 0


def _cmd_cluster(args: argparse.Namespace) -> int:
    settings = get_settings()
    engine = create_db_engine(settings.database_url)
    session_factory = create_session_factory(engine)
    try:
        with session_factory() as session:
            articles, vectors = load_article_embeddings(session, args.model)
            if not articles:
                print(
                    json.dumps({"error": f"No embeddings found for model={args.model!r}"}),
                    file=sys.stderr,
                )
                return 1

            result, groups = cluster_articles_hdbscan(
                articles,
                vectors,
                model_name=args.model,
                min_cluster_size=args.min_cluster_size,
                min_samples=args.min_samples,
                max_window_days=args.max_window_days,
            )
            params = {
                "min_cluster_size": args.min_cluster_size,
                "min_samples": args.min_samples,
                "max_window_days": args.max_window_days,
            }
            if args.persist:
                persist_clusters(session, articles, result, groups, params)

            stability = measure_subsample_stability(
                articles,
                vectors,
                model_name=args.model,
                full_labels=result.labels,
                min_cluster_size=args.min_cluster_size,
                min_samples=args.min_samples,
                max_window_days=args.max_window_days,
            )
            sem_pairs = find_semantic_pairs(
                articles,
                vectors,
                syndicated_threshold=args.syndicated_threshold,
                related_threshold=args.related_threshold,
            )
            syndicated_count = sum(
                1 for p in sem_pairs if p.category == "semantic_syndicated_candidate"
            )
            related_count = sum(1 for p in sem_pairs if p.category == "related_event_candidate")

            compare_ari: float | None = None
            if args.compare_model:
                cmp_articles, cmp_vecs = load_article_embeddings(session, args.compare_model)
                if [a.article_id for a in cmp_articles] == [a.article_id for a in articles]:
                    cmp_res, _ = cluster_articles_hdbscan(
                        cmp_articles,
                        cmp_vecs,
                        model_name=args.compare_model,
                        min_cluster_size=args.min_cluster_size,
                        min_samples=args.min_samples,
                        max_window_days=args.max_window_days,
                    )
                    compare_ari = compare_labelings_ari(result.labels, cmp_res.labels)

            report = {
                "run_id": result.run_id,
                "model_name": result.model_name,
                "algorithm": result.algorithm,
                "persisted": bool(args.persist),
                "total_articles": len(articles),
                "n_clusters": result.n_clusters,
                "n_clustered": result.n_clustered,
                "n_noise": result.n_noise,
                "noise_ratio": round(result.n_noise / max(len(articles), 1), 4),
                "silhouette_cosine": result.silhouette_cosine,
                "mean_intra_cosine": result.mean_intra_cosine,
                "max_span_hours": result.max_span_hours,
                "stability_subsample_ari": stability,
                "compare_model": args.compare_model,
                "compare_ari": compare_ari,
                "semantic_pair_summary": {
                    "syndicated_candidates_returned": syndicated_count,
                    "related_candidates_returned": related_count,
                },
            }
            print(json.dumps(report, indent=2))
    finally:
        engine.dispose()
    return 0


def _cmd_clusters(args: argparse.Namespace) -> int:
    settings = get_settings()
    engine = create_db_engine(settings.database_url)
    session_factory = create_session_factory(engine)
    try:
        with session_factory() as session:
            emb_models = dict(
                session.execute(
                    select(EmbeddingMetadata.model_name, func.count(EmbeddingMetadata.embedding_id))
                    .group_by(EmbeddingMetadata.model_name)
                ).all()
            )
            latest_run = session.execute(
                select(StoryCluster.clustering_run_id)
                .order_by(StoryCluster.created_at_utc.desc())
                .limit(1)
            ).scalar_one_or_none()
            if latest_run is None:
                print(json.dumps({"embeddings_by_model": emb_models, "clusters": []}, indent=2))
                return 0
            clusters = (
                session.execute(
                    select(StoryCluster)
                    .where(StoryCluster.clustering_run_id == latest_run)
                    .order_by(StoryCluster.article_count.desc(), StoryCluster.source_count.desc())
                    .limit(args.limit)
                )
                .scalars()
                .all()
            )
            payload = {
                "embeddings_by_model": emb_models,
                "latest_run_id": latest_run,
                "model_name": clusters[0].model_name if clusters else None,
                "clusters": [
                    {
                        "cluster_label": c.cluster_label,
                        "article_count": c.article_count,
                        "source_count": c.source_count,
                        "mean_cosine_similarity": c.mean_cosine_similarity,
                        "earliest_published_utc": (
                            c.earliest_published_utc.isoformat()
                            if c.earliest_published_utc
                            else None
                        ),
                        "latest_published_utc": (
                            c.latest_published_utc.isoformat() if c.latest_published_utc else None
                        ),
                        "representative_title": c.representative_title,
                    }
                    for c in clusters
                ],
            }
            print(json.dumps(payload, indent=2))
    finally:
        engine.dispose()
    return 0


def _cmd_extract_entities(args: argparse.Namespace) -> int:
    settings = get_settings()
    registry = load_entity_registry(settings.companies_config_path)
    nlp = None if args.no_spacy else load_spacy_model(args.spacy_model)
    extractor = FinancialEntityExtractor(registry, spacy_nlp=nlp)

    engine = create_db_engine(settings.database_url)
    session_factory = create_session_factory(engine)
    try:
        with session_factory() as session:
            report = run_entity_extraction(session, registry, extractor, rebuild=True)
    finally:
        engine.dispose()

    print(json.dumps(asdict(report), indent=2))
    return 0


def _cmd_entities(args: argparse.Namespace) -> int:
    settings = get_settings()
    engine = create_db_engine(settings.database_url)
    session_factory = create_session_factory(engine)
    try:
        with session_factory() as session:
            by_type = dict(
                session.execute(
                    select(ArticleEntity.entity_type, func.count(ArticleEntity.entity_id)).group_by(
                        ArticleEntity.entity_type
                    )
                ).all()
            )
            by_event = dict(
                session.execute(
                    select(FinancialEvent.event_type, func.count(FinancialEvent.event_id)).group_by(
                        FinancialEvent.event_type
                    )
                ).all()
            )
            top_companies = [
                {"name": name, "ticker": tk, "mentions": cnt}
                for name, tk, cnt in session.execute(
                    select(
                        ArticleEntity.normalized_name,
                        ArticleEntity.ticker_symbol,
                        func.count(ArticleEntity.entity_id).label("cnt"),
                    )
                    .where(ArticleEntity.company_id.is_not(None))
                    .group_by(ArticleEntity.normalized_name, ArticleEntity.ticker_symbol)
                    .order_by(func.count(ArticleEntity.entity_id).desc())
                    .limit(args.limit)
                ).all()
            ]
            print(
                json.dumps(
                    {
                        "entity_counts_by_type": by_type,
                        "event_counts_by_type": by_event,
                        "top_resolved_entities": top_companies,
                    },
                    indent=2,
                )
            )
    finally:
        engine.dispose()
    return 0


def _cmd_analyze_sentiment(args: argparse.Namespace) -> int:
    settings = get_settings()
    analyzer = (
        LexiconBaselineAnalyzer()
        if args.backend == "lexicon"
        else FinBertAnalyzer(model_name=args.model)
    )
    engine = create_db_engine(settings.database_url)
    session_factory = create_session_factory(engine)
    try:
        with session_factory() as session:
            report = run_sentiment_analysis(
                session,
                analyzer,
                batch_size=args.batch_size,
                include_entities=not args.article_only,
            )
            output: dict[str, object] = asdict(report)
            if args.compare_model:
                output["comparison"] = compare_sentiment_models(
                    session, args.compare_model, analyzer.model_name
                )
    finally:
        engine.dispose()

    print(json.dumps(output, indent=2))
    return 0


def _cmd_sentiment(args: argparse.Namespace) -> int:
    settings = get_settings()
    engine = create_db_engine(settings.database_url)
    session_factory = create_session_factory(engine)
    try:
        with session_factory() as session:
            summary = summarize_sentiment(session, args.model)
    finally:
        engine.dispose()

    print(json.dumps(summary, indent=2))
    return 0


def _cmd_index_rag(args: argparse.Namespace) -> int:
    settings = get_settings()
    encoder = SentenceTransformerEncoder(model_name=args.model, device="cpu")
    engine = create_db_engine(settings.database_url)
    session_factory = create_session_factory(engine)
    try:
        with session_factory() as session:
            stats = build_qdrant_index(
                session,
                encoder,
                settings.qdrant_path,
                strategy=args.strategy,
                chunk_size=args.chunk_size,
                overlap=args.overlap,
                batch_size=args.batch_size,
            )
    finally:
        engine.dispose()
    print(json.dumps(asdict(stats), indent=2))
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    settings = get_settings()
    encoder = SentenceTransformerEncoder(model_name=settings.embedding_model, device="cpu")
    llm = build_llm_client(settings)
    engine = create_db_engine(settings.database_url)
    session_factory = create_session_factory(engine)
    try:
        with (
            session_factory() as session,
            HybridRetriever(settings.qdrant_path, encoder) as retriever,
        ):
            res = answer_question(
                session,
                retriever,
                args.question,
                llm_client=llm,
                mode=args.mode,
                top_k=args.top_k,
            )
    finally:
        engine.dispose()
    print(json.dumps(asdict(res), indent=2, default=str))
    return 0


def _cmd_eval_retrieval(args: argparse.Namespace) -> int:
    from pathlib import Path

    settings = get_settings()
    encoder = SentenceTransformerEncoder(model_name=settings.embedding_model, device="cpu")
    with HybridRetriever(settings.qdrant_path, encoder) as retriever:
        report = run_retrieval_benchmark(
            Path(args.dataset),
            retriever,
            split=args.split,
            top_k=args.top_k,
        )
    print(json.dumps(report, indent=2))
    return 0


def _cmd_eval_generation(args: argparse.Namespace) -> int:
    from pathlib import Path

    settings = get_settings()
    llm = build_llm_client(settings)
    if llm is None:
        print(json.dumps({"error": "No LLM client configured"}), file=sys.stderr)
        return 1
    encoder = SentenceTransformerEncoder(model_name=settings.embedding_model, device="cpu")
    engine = create_db_engine(settings.database_url)
    session_factory = create_session_factory(engine)
    try:
        with (
            session_factory() as session,
            HybridRetriever(settings.qdrant_path, encoder) as retriever,
        ):
            report = run_generation_benchmark(
                Path(args.dataset),
                session,
                retriever,
                llm,
                split=args.split,
                mode=args.mode,
                top_k=args.top_k,
                max_answerable=args.max_answerable,
                max_unanswerable=args.max_unanswerable,
            )
    finally:
        engine.dispose()
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def _cmd_digest(args: argparse.Namespace) -> int:
    from datetime import UTC, datetime
    from pathlib import Path

    settings = get_settings()
    engine = create_db_engine(settings.database_url)
    session_factory = create_session_factory(engine)
    try:
        with session_factory() as session:
            md = generate_daily_digest(session, lookback_hours=args.lookback_hours)
            total = session.scalar(select(func.count(Article.article_id))) or 0
            title = f"MarketPulse Daily Digest {datetime.now(tz=UTC).strftime('%Y-%m-%d')}"
            if args.save:
                session.add(
                    GeneratedDigest(
                        digest_type="daily",
                        title=title,
                        markdown_content=md,
                        sentiment_model="ProsusAI/finbert",
                        article_count_snapshot=int(total),
                    )
                )
                session.commit()
    finally:
        engine.dispose()
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")
        print(f"Wrote digest to {out_path}")
    else:
        print(md)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="marketpulse", description="MarketPulse CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_sources = sub.add_parser("sources", help="List configured news sources")
    p_sources.add_argument("--enabled-only", action="store_true", help="Show only enabled feeds")
    p_sources.set_defaults(func=_cmd_sources)

    p_ingest = sub.add_parser("ingest", help="Run authentic RSS ingestion pipeline")
    p_ingest.add_argument(
        "--source",
        action="append",
        help="Optional source_id to ingest (repeatable). Defaults to all enabled sources.",
    )
    p_ingest.set_defaults(func=_cmd_ingest)

    p_status = sub.add_parser("status", help="Show database counts and latest ingestion run")
    p_status.set_defaults(func=_cmd_status)

    p_embed = sub.add_parser("embed", help="Compute and store article embeddings (Phase 2)")
    p_embed.add_argument(
        "--backend", choices=["st", "tfidf"], default="st", help="Embedding backend"
    )
    p_embed.add_argument(
        "--model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Sentence-transformers model name (when --backend=st)",
    )
    p_embed.add_argument("--max-features", type=int, default=5000, help="TF-IDF vocab cap")
    p_embed.add_argument("--batch-size", type=int, default=32, help="Encoding batch size")
    p_embed.add_argument("--force", action="store_true", help="Re-embed all articles")
    p_embed.set_defaults(func=_cmd_embed)

    p_cluster = sub.add_parser("cluster", help="Run time-windowed HDBSCAN clustering (Phase 2)")
    p_cluster.add_argument(
        "--model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Stored embedding model_name to cluster",
    )
    p_cluster.add_argument("--min-cluster-size", type=int, default=2)
    p_cluster.add_argument("--min-samples", type=int, default=2)
    p_cluster.add_argument("--max-window-days", type=float, default=7.0)
    p_cluster.add_argument("--syndicated-threshold", type=float, default=0.88)
    p_cluster.add_argument("--related-threshold", type=float, default=0.72)
    p_cluster.add_argument("--compare-model", default=None, help="Optional model_name for ARI")
    p_cluster.add_argument("--persist", action="store_true", help="Persist clusters to DB")
    p_cluster.set_defaults(func=_cmd_cluster)

    p_clusters = sub.add_parser("clusters", help="List persisted story clusters")
    p_clusters.add_argument("--limit", type=int, default=15)
    p_clusters.set_defaults(func=_cmd_clusters)

    p_extract = sub.add_parser("extract-entities", help="Run NER, ticker mapping, events (Phase 3)")
    p_extract.add_argument("--spacy-model", default="en_core_web_sm")
    p_extract.add_argument("--no-spacy", action="store_true", help="Disable spaCy NER")
    p_extract.set_defaults(func=_cmd_extract_entities)

    p_ents = sub.add_parser("entities", help="Show extracted entity and event summaries")
    p_ents.add_argument("--limit", type=int, default=20)
    p_ents.set_defaults(func=_cmd_entities)

    p_run_sent = sub.add_parser(
        "analyze-sentiment", help="Run article & entity-aware sentiment (Phase 4)"
    )
    p_run_sent.add_argument("--backend", choices=["finbert", "lexicon"], default="finbert")
    p_run_sent.add_argument("--model", default="ProsusAI/finbert")
    p_run_sent.add_argument("--batch-size", type=int, default=16)
    p_run_sent.add_argument("--article-only", action="store_true")
    p_run_sent.add_argument("--compare-model", default=None)
    p_run_sent.set_defaults(func=_cmd_analyze_sentiment)

    p_sent = sub.add_parser("sentiment", help="Show company & sector sentiment summaries")
    p_sent.add_argument("--model", default="ProsusAI/finbert")
    p_sent.set_defaults(func=_cmd_sentiment)

    p_idx = sub.add_parser("index-rag", help="Chunk articles and rebuild local Qdrant (Phase 5)")
    p_idx.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    p_idx.add_argument(
        "--strategy",
        choices=["title_plus_fixed", "sentence", "full_article"],
        default="title_plus_fixed",
    )
    p_idx.add_argument("--chunk-size", type=int, default=600)
    p_idx.add_argument("--overlap", type=int, default=100)
    p_idx.add_argument("--batch-size", type=int, default=32)
    p_idx.set_defaults(func=_cmd_index_rag)

    p_ask = sub.add_parser("ask", help="Query authentic articles with citations (Phase 5/9)")
    p_ask.add_argument("question", help="Natural-language financial question")
    p_ask.add_argument("--mode", choices=["dense", "bm25", "hybrid_rrf"], default="hybrid_rrf")
    p_ask.add_argument("--top-k", type=int, default=5)
    p_ask.set_defaults(func=_cmd_ask)

    p_eval = sub.add_parser(
        "eval-retrieval", help="Evaluate dense vs bm25 vs hybrid_rrf on real benchmark (Phase 6/9)"
    )
    p_eval.add_argument("--dataset", required=True, help="Path to benchmark JSONL")
    p_eval.add_argument("--split", choices=["all", "dev", "test"], default="test")
    p_eval.add_argument("--top-k", type=int, default=5)
    p_eval.set_defaults(func=_cmd_eval_retrieval)

    p_eval_gen = sub.add_parser(
        "eval-generation", help="Evaluate live grounded RAG generation on benchmark (Phase 5/6)"
    )
    p_eval_gen.add_argument("--dataset", required=True, help="Path to benchmark JSONL")
    p_eval_gen.add_argument("--split", choices=["all", "dev", "test"], default="test")
    p_eval_gen.add_argument("--mode", choices=["dense", "bm25", "hybrid_rrf"], default="hybrid_rrf")
    p_eval_gen.add_argument("--top-k", type=int, default=5)
    p_eval_gen.add_argument("--max-answerable", type=int, default=None)
    p_eval_gen.add_argument("--max-unanswerable", type=int, default=None)
    p_eval_gen.add_argument("--out", default=None, help="Optional JSON report path")
    p_eval_gen.set_defaults(func=_cmd_eval_generation)

    p_dig = sub.add_parser("digest", help="Generate cited daily market digest (Phase 18)")
    p_dig.add_argument("--lookback-hours", type=int, default=48)
    p_dig.add_argument("--out", default=None, help="Optional Markdown output path")
    p_dig.add_argument("--save", action="store_true", help="Save digest row in DB")
    p_dig.set_defaults(func=_cmd_digest)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
