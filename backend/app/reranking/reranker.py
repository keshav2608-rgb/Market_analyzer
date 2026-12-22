"""Cross-encoder reranking, MMR diversity selection, and contextual compression (Phase 10)."""

from __future__ import annotations

import re
from dataclasses import replace

import numpy as np

from app.rag.prompts import EvidenceChunk

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"[a-z0-9]+")


def mmr_rerank(
    candidates: list[EvidenceChunk],
    query_vector: np.ndarray,
    candidate_vectors: np.ndarray,
    *,
    top_k: int = 5,
    lambda_mult: float = 0.7,
) -> list[EvidenceChunk]:
    """Select diverse yet relevant chunks via Maximal Marginal Relevance (MMR)."""
    n = len(candidates)
    if n == 0 or top_k <= 0:
        return []
    k = min(top_k, n)

    q_norm = np.linalg.norm(query_vector)
    q = query_vector / (q_norm if q_norm > 0 else 1.0)
    c_norms = np.linalg.norm(candidate_vectors, axis=1, keepdims=True)
    c_norms = np.where(c_norms == 0, 1.0, c_norms)
    c_normed = candidate_vectors / c_norms

    rel_scores = c_normed @ q
    sim_matrix = c_normed @ c_normed.T

    selected: list[int] = []
    remaining = list(range(n))

    first = int(remaining[int(np.argmax(rel_scores[remaining]))])
    selected.append(first)
    remaining.remove(first)

    while remaining and len(selected) < k:
        best_idx = remaining[0]
        best_score = -1e9
        for idx in remaining:
            max_sim = float(np.max(sim_matrix[idx, selected]))
            score = lambda_mult * float(rel_scores[idx]) - (1.0 - lambda_mult) * max_sim
            if score > best_score:
                best_score = score
                best_idx = idx
        selected.append(best_idx)
        remaining.remove(best_idx)

    return [
        replace(candidates[idx], citation_index=rank, score=round(float(rel_scores[idx]), 4))
        for rank, idx in enumerate(selected, start=1)
    ]


class CrossEncoderReranker:
    """Lazy-loading sentence-transformers CrossEncoder reranker (CPU-friendly)."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self._model = None

    def _ensure_loaded(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name, device="cpu")
        return self._model

    def rerank(
        self,
        question: str,
        candidates: list[EvidenceChunk],
        *,
        top_k: int = 5,
    ) -> list[EvidenceChunk]:
        if not candidates:
            return []
        model = self._ensure_loaded()
        pairs = [(question, c.text) for c in candidates]
        scores = model.predict(pairs, show_progress_bar=False)
        ranked = sorted(
            zip(candidates, scores, strict=True),
            key=lambda x: float(x[1]),
            reverse=True,
        )[:top_k]
        return [
            replace(chunk, citation_index=rank, score=round(float(score), 4))
            for rank, (chunk, score) in enumerate(ranked, start=1)
        ]


def compress_evidence_sentences(
    question: str,
    chunks: list[EvidenceChunk],
    *,
    max_chars_per_chunk: int = 420,
) -> list[EvidenceChunk]:
    """Extractive compression: keep headline + top query-overlapping sentences verbatim."""
    q_tokens = set(_WORD_RE.findall(question.lower()))
    out: list[EvidenceChunk] = []
    for chunk in chunks:
        if len(chunk.text) <= max_chars_per_chunk:
            out.append(chunk)
            continue
        lines = chunk.text.split("\n", 1)
        headline = lines[0].strip()
        body = lines[1].strip() if len(lines) > 1 else ""
        if not body:
            out.append(chunk)
            continue

        sentences = [s.strip() for s in _SENT_SPLIT_RE.split(body) if s.strip()]
        scored = []
        for idx, sent in enumerate(sentences):
            s_toks = set(_WORD_RE.findall(sent.lower()))
            overlap = len(q_tokens & s_toks) / max(len(q_tokens), 1)
            lead_bonus = 0.05 if idx == 0 else 0.0
            scored.append((overlap + lead_bonus, idx, sent))
        scored.sort(key=lambda x: (x[0], -x[1]), reverse=True)

        chosen_idxs: list[int] = []
        total_len = len(headline) + 1
        for _score, idx, sent in scored:
            if total_len + len(sent) + 1 <= max_chars_per_chunk or not chosen_idxs:
                chosen_idxs.append(idx)
                total_len += len(sent) + 1
        chosen_idxs.sort()
        compressed_body = " ".join(sentences[i] for i in chosen_idxs)
        out.append(replace(chunk, text=f"{headline}\n{compressed_body}"))
    return out


def compute_source_diversity(chunks: list[EvidenceChunk]) -> float:
    """Fraction of unique publishers represented in the top-K chunks."""
    if not chunks:
        return 0.0
    return round(len({c.publisher for c in chunks}) / len(chunks), 4)


def estimate_context_tokens(chunks: list[EvidenceChunk]) -> int:
    return sum(max(1, len(c.text) // 4) for c in chunks)
