"""Embedding encoders: TF-IDF baseline and sentence-transformers dense models."""

from __future__ import annotations

import hashlib
from typing import Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def build_article_text(title: str, content: str, *, max_chars: int = 2000) -> str:
    """Build canonical embedding input text keeping the headline prominent."""
    clean_title = title.strip()
    clean_content = content.strip()
    if clean_content:
        return f"{clean_title}\n{clean_content}"[:max_chars]
    return clean_title[:max_chars]


def compute_input_hash(text: str) -> str:
    """SHA-256 hash of embedding input text for incremental caching."""
    return hashlib.sha256(text.encode()).hexdigest()


class EncoderBackend(Protocol):
    """Minimal protocol shared by TF-IDF, sentence-transformers, and test fakes."""

    model_name: str

    def encode(self, texts: list[str], *, batch_size: int = 32) -> np.ndarray:
        """Return L2-normalized float32 array of shape (len(texts), dim)."""
        ...


class TfidfBaselineEncoder:
    """Lexical TF-IDF baseline encoder (fit per corpus; not for single-item incremental updates)."""

    def __init__(self, *, max_features: int = 5000, ngram_range: tuple[int, int] = (1, 2)) -> None:
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.model_name = f"tfidf-baseline-{max_features}"

    def encode(self, texts: list[str], *, batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            sublinear_tf=True,
            stop_words="english",
            dtype=np.float32,
        )
        matrix = vectorizer.fit_transform(texts)
        normalized = normalize(matrix, norm="l2", axis=1)
        return normalized.toarray().astype(np.float32, copy=False)


class SentenceTransformerEncoder:
    """Lazy-loading dense bi-encoder backed by sentence-transformers (CPU-friendly)."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        *,
        device: str = "cpu",
        query_prefix: str = "",
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.query_prefix = query_prefix
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def encode(self, texts: list[str], *, batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        model = self._load()
        prepared = [f"{self.query_prefix}{t}" for t in texts] if self.query_prefix else texts
        vectors = model.encode(
            prepared,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)
