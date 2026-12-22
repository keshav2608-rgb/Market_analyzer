"""Unit tests for Phase 7 chunking strategies and Phase 10 MMR / compression."""

from __future__ import annotations

import numpy as np

from app.rag.chunking import chunk_article
from app.rag.prompts import EvidenceChunk
from app.reranking.reranker import (
    compress_evidence_sentences,
    compute_source_diversity,
    estimate_context_tokens,
    mmr_rerank,
)


def _chunk(idx: int, pub: str, text: str, score: float = 0.5) -> EvidenceChunk:
    return EvidenceChunk(
        citation_index=idx,
        article_id=f"a{idx}",
        chunk_id=f"c{idx}",
        title=f"Title {idx}",
        publisher=pub,
        authority_tier="secondary_reporting",
        published_at_utc="2026-12-22T10:00:00+00:00",
        timestamp_precision="datetime",
        original_url=f"https://example.com/{idx}",
        content_status="rss_excerpt_only",
        text=text,
        score=score,
    )


def test_recursive_and_parent_child_chunking() -> None:
    content = (
        "Paragraph one talks about NVIDIA chip restrictions in export policy. "
        "It mentions AMD and Broadcom as well.\n\n"
        "Paragraph two discusses Federal Reserve interest rate expectations and inflation data "
        "scheduled for release later this week."
    )
    rec = chunk_article("Tech Update", content, strategy="recursive", chunk_size=140)
    assert len(rec) >= 2
    assert all(c.text.startswith("Tech Update\n") for c in rec)

    pc = chunk_article("Tech Update", content, strategy="parent_child", chunk_size=180)
    assert len(pc) >= 2
    assert all(c.parent_text is not None and "Federal Reserve" in c.parent_text for c in pc)


def test_mmr_diversity_and_compression() -> None:
    # c1 and c2 are near-identical vectors; c3 is orthogonal but relevant
    q = np.array([1.0, 0.2, 0.0], dtype=np.float32)
    vecs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.99, 0.01, 0.0],
            [0.7, 0.7, 0.0],
        ],
        dtype=np.float32,
    )
    cands = [
        _chunk(1, "Mint", "Nvidia fell 5% on chip curbs."),
        _chunk(2, "ET", "Nvidia dropped 5% on export curbs."),
        _chunk(3, "CNBC", "AMD fell 8% and Nasdaq slid 2%."),
    ]
    ranked = mmr_rerank(cands, q, vecs, top_k=2, lambda_mult=0.5)
    assert [c.chunk_id for c in ranked] == ["c2", "c3"]
    assert compute_source_diversity(ranked) == 1.0

    long_text = (
        "Semiconductor Selloff\n"
        "Unrelated boilerplate sentence one about weather and sports coverage. "
        "Unrelated boilerplate sentence two about holiday travel and flights across Europe. "
        "NVIDIA fell 5.3% after the US House approved tighter chip export curbs to China. "
        "Unrelated trailing sentence about streaming services and box office numbers today."
    )
    compressed = compress_evidence_sentences(
        "What happened to NVIDIA chip export curbs?",
        [_chunk(1, "Mint", long_text)],
        max_chars_per_chunk=220,
    )
    assert "NVIDIA fell 5.3%" in compressed[0].text
    assert len(compressed[0].text) < len(long_text)
    assert estimate_context_tokens(compressed) < estimate_context_tokens(
        [_chunk(1, "Mint", long_text)]
    )
