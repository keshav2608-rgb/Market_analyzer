"""Benchmark runner comparing dense, BM25, and hybrid_rrf retrieval on real QA JSONL."""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from pathlib import Path

from sqlalchemy.orm import Session

from app.evaluation.metrics import QueryEvalResult, aggregate_metrics, compute_retrieval_metrics
from app.rag.llm import LLMClient
from app.rag.pipeline import answer_question
from app.rag.retriever import HybridRetriever

_WORD_RE = re.compile(r"[a-z0-9]+")


def compute_token_f1(prediction: str, reference: str) -> float:
    """Compute bag-of-words token F1 (lexical overlap heuristic, not semantic faithfulness)."""
    pred_toks = _WORD_RE.findall(prediction.lower())
    ref_toks = _WORD_RE.findall(reference.lower())
    if not pred_toks or not ref_toks:
        return 0.0
    common = sum((Counter(pred_toks) & Counter(ref_toks)).values())
    if common == 0:
        return 0.0
    precision = common / len(pred_toks)
    recall = common / len(ref_toks)
    return round(2 * precision * recall / (precision + recall), 4)


def load_benchmark_jsonl(path: Path, *, split: str = "all") -> list[dict[str, object]]:
    items: list[dict[str, object]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if split != "all" and row.get("split") != split:
            continue
        items.append(row)
    return items


def run_retrieval_benchmark(
    dataset_path: Path,
    retriever: HybridRetriever,
    *,
    split: str = "test",
    top_k: int = 5,
    modes: tuple[str, ...] = ("dense", "bm25", "hybrid_rrf"),
) -> dict[str, object]:
    """Measure Recall@k, Precision@k, MRR, nDCG@k and latency across retrieval modes."""
    questions = load_benchmark_jsonl(dataset_path, split=split)
    summary_by_mode: dict[str, object] = {}

    for mode in modes:
        per_q: list[QueryEvalResult] = []
        for q in questions:
            qid = str(q["question_id"])
            qtext = str(q["question"])
            qtype = str(q.get("question_type", "general"))
            answerable = bool(q.get("answerable", True))
            relevant_ids = [str(x) for x in (q.get("relevant_article_ids") or [])]  # type: ignore[union-attr]

            t0 = time.perf_counter()
            hits = retriever.retrieve(qtext, mode=mode, top_k=top_k)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            hit_ids = [h.article_id for h in hits]

            if answerable and relevant_ids:
                rec, prec, mrr, ndcg = compute_retrieval_metrics(hit_ids, relevant_ids, k=top_k)
                per_q.append(
                    QueryEvalResult(
                        question_id=qid,
                        question_type=qtype,
                        answerable=True,
                        recall_at_k=rec,
                        precision_at_k=prec,
                        mrr=mrr,
                        ndcg_at_k=ndcg,
                        retrieved_article_ids=hit_ids,
                        latency_ms=latency_ms,
                    )
                )
            else:
                per_q.append(
                    QueryEvalResult(
                        question_id=qid,
                        question_type=qtype,
                        answerable=False,
                        recall_at_k=None,
                        precision_at_k=None,
                        mrr=None,
                        ndcg_at_k=None,
                        retrieved_article_ids=hit_ids,
                        latency_ms=latency_ms,
                    )
                )
        summary_by_mode[mode] = aggregate_metrics(per_q)

    return {
        "dataset": str(dataset_path),
        "split": split,
        "top_k": top_k,
        "modes": summary_by_mode,
        "generation_metrics": {
            "note": "Run `marketpulse eval-generation` to measure live LLM generation metrics.",
            "faithfulness": "Not measured (semantic faithfulness requires human or judge model)",
            "answer_correctness": "Not measured (see eval-generation lexical_answer_f1)",
            "abstention_accuracy": "Not measured (see eval-generation)",
        },
    }


def run_generation_benchmark(
    dataset_path: Path,
    session: Session,
    retriever: HybridRetriever,
    llm_client: LLMClient,
    *,
    split: str = "test",
    mode: str = "hybrid_rrf",
    top_k: int = 5,
    max_answerable: int | None = None,
    max_unanswerable: int | None = None,
) -> dict[str, object]:
    """Run live grounded RAG generation against real QA items and report honest metrics."""
    rows = load_benchmark_jsonl(dataset_path, split=split)
    answerable_rows = [r for r in rows if bool(r.get("answerable", True))]
    unanswerable_rows = [r for r in rows if not bool(r.get("answerable", True))]
    if max_answerable is not None:
        answerable_rows = answerable_rows[:max_answerable]
    if max_unanswerable is not None:
        unanswerable_rows = unanswerable_rows[:max_unanswerable]
    selected = answerable_rows + unanswerable_rows

    samples: list[dict[str, object]] = []
    latencies: list[float] = []
    f1_scores: list[float] = []
    valid_citations = 0
    valid_nonzero_cit_ans = 0
    has_citation_ans = 0
    ans_answered = 0
    ans_false_abst = 0
    unans_correct_abst = 0
    llm_ok = 0
    llm_err = 0
    total_prompt_tok = 0
    total_comp_tok = 0

    for q in selected:
        qid = str(q["question_id"])
        qtext = str(q["question"])
        answerable = bool(q.get("answerable", True))
        expected = str(q.get("expected_answer") or "")

        res = answer_question(
            session,
            retriever,
            qtext,
            llm_client=llm_client,
            mode=mode,
            top_k=top_k,
        )
        latencies.append(res.latency_ms)
        if res.llm_available:
            llm_ok += 1
        else:
            llm_err += 1
        if res.prompt_tokens is not None:
            total_prompt_tok += res.prompt_tokens
        if res.completion_tokens is not None:
            total_comp_tok += res.completion_tokens

        cit_ok = bool(res.citation_check.get("all_citations_valid"))
        has_cit = bool(res.citation_check.get("has_any_citation"))
        if cit_ok:
            valid_citations += 1

        f1: float | None = None
        if answerable:
            if res.abstained:
                ans_false_abst += 1
            else:
                ans_answered += 1
                if has_cit:
                    has_citation_ans += 1
                    if cit_ok:
                        valid_nonzero_cit_ans += 1
            if expected:
                f1 = compute_token_f1(res.answer, expected)
                f1_scores.append(f1)
        elif res.abstained:
            unans_correct_abst += 1

        samples.append(
            {
                "question_id": qid,
                "question": qtext,
                "answerable": answerable,
                "abstained": res.abstained,
                "llm_available": res.llm_available,
                "all_citations_valid": cit_ok,
                "has_any_citation": has_cit,
                "invalid_indices": res.citation_check.get("invalid_indices", []),
                "lexical_f1": f1,
                "latency_ms": res.latency_ms,
                "prompt_tokens": res.prompt_tokens,
                "completion_tokens": res.completion_tokens,
                "answer_preview": res.answer[:400],
            }
        )

    latencies_sorted = sorted(latencies)
    n_total = len(selected)
    n_ans = len(answerable_rows)
    n_unans = len(unanswerable_rows)

    return {
        "dataset": str(dataset_path),
        "split": split,
        "mode": mode,
        "top_k": top_k,
        "llm_provider": llm_client.provider,
        "llm_model": llm_client.model,
        "total_evaluated": n_total,
        "answerable_evaluated": n_ans,
        "unanswerable_evaluated": n_unans,
        "llm_success_count": llm_ok,
        "llm_error_count": llm_err,
        "citation_validity_rate": round(valid_citations / n_total, 4) if n_total else None,
        "valid_nonzero_citation_rate_answerable": (
            round(valid_nonzero_cit_ans / ans_answered, 4) if ans_answered else None
        ),
        "has_citation_rate_answerable": (
            round(has_citation_ans / ans_answered, 4) if ans_answered else None
        ),
        "abstention_accuracy_unanswerable": (
            round(unans_correct_abst / n_unans, 4) if n_unans else None
        ),
        "false_abstention_rate_answerable": (
            round(ans_false_abst / n_ans, 4) if n_ans else None
        ),
        "lexical_answer_f1_heuristic": (
            round(sum(f1_scores) / len(f1_scores), 4) if f1_scores else None
        ),
        "faithfulness_semantic": "Not measured (requires human or separate judge evaluation)",
        "latency_p50_ms": (
            round(latencies_sorted[len(latencies_sorted) // 2], 2) if latencies_sorted else None
        ),
        "latency_p95_ms": (
            round(
                latencies_sorted[min(len(latencies_sorted) - 1, int(len(latencies_sorted) * 0.95))],
                2,
            )
            if latencies_sorted
            else None
        ),
        "total_prompt_tokens": total_prompt_tok,
        "total_completion_tokens": total_comp_tok,
        "samples": samples,
    }
