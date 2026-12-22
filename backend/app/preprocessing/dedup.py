"""Exact SHA-256 hashing and Phase 1 baseline title-Jaccard near-duplicate detection."""

from __future__ import annotations

import hashlib

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "the",
        "to",
        "with",
    }
)


def compute_content_hash(title: str, content: str) -> str:
    """Compute SHA-256 digest of normalized headline + content."""
    payload = f"{title.strip()}\n{content.strip()}".encode()
    return hashlib.sha256(payload).hexdigest()


def tokenize_title(normalized_title: str) -> frozenset[str]:
    """Tokenize a normalized headline into meaningful comparison words."""
    return frozenset(
        tok for tok in normalized_title.split() if len(tok) > 1 and tok not in _STOPWORDS
    )


def jaccard_similarity(tokens_a: frozenset[str], tokens_b: frozenset[str]) -> float:
    """Compute token Jaccard similarity in [0.0, 1.0]."""
    if not tokens_a or not tokens_b:
        return 0.0
    union = len(tokens_a | tokens_b)
    if union == 0:
        return 0.0
    return len(tokens_a & tokens_b) / union


def find_near_duplicate_title(
    title_normalized: str,
    candidates: list[tuple[str, str]],
    *,
    threshold: float = 0.80,
    min_tokens: int = 5,
) -> tuple[str, float] | None:
    """Return (article_id, score) of the best matching headline above threshold, else None.

    Requires at least `min_tokens` meaningful tokens to avoid colliding generic labels
    such as 'Q3 Earnings Results'.
    """
    target_tokens = tokenize_title(title_normalized)
    if len(target_tokens) < min_tokens:
        return None

    best_id: str | None = None
    best_score = 0.0
    for article_id, cand_title_norm in candidates:
        cand_tokens = tokenize_title(cand_title_norm)
        if len(cand_tokens) < min_tokens:
            continue
        score = jaccard_similarity(target_tokens, cand_tokens)
        if score >= threshold and score > best_score:
            best_score = score
            best_id = article_id

    if best_id is None:
        return None
    return best_id, round(best_score, 4)
