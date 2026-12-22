"""Sentiment analyzers (lexicon baseline + ProsusAI/finbert) and contrastive clause extraction."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_CONTRAST_SPLIT_RE = re.compile(
    r"\b(?:while|whereas|but|however|although|though|even as|despite)\b",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[a-z]+")

_POSITIVE_WORDS = frozenset(
    {
        "beat",
        "beats",
        "boost",
        "boosts",
        "climb",
        "climbs",
        "eases",
        "expand",
        "expands",
        "gain",
        "gains",
        "gained",
        "grow",
        "grows",
        "growth",
        "high",
        "higher",
        "improve",
        "improves",
        "jump",
        "jumps",
        "outperform",
        "profit",
        "profits",
        "rally",
        "rallies",
        "record",
        "rebound",
        "rebounds",
        "resilient",
        "rise",
        "rises",
        "rose",
        "soar",
        "soars",
        "strong",
        "surge",
        "surges",
        "up",
        "upgrade",
        "upgrades",
        "win",
        "wins",
    }
)
_NEGATIVE_WORDS = frozenset(
    {
        "concern",
        "concerns",
        "crash",
        "crashes",
        "crashing",
        "curb",
        "curbs",
        "cut",
        "cuts",
        "decline",
        "declines",
        "declining",
        "dip",
        "dips",
        "downgrade",
        "downgrades",
        "drop",
        "drops",
        "fall",
        "falls",
        "fell",
        "fear",
        "fears",
        "hit",
        "hits",
        "loss",
        "losses",
        "lower",
        "miss",
        "misses",
        "penalty",
        "plunge",
        "plunges",
        "pressure",
        "risk",
        "risks",
        "selloff",
        "sink",
        "sinks",
        "slide",
        "slides",
        "slump",
        "slumps",
        "violation",
        "violations",
        "weak",
        "weaken",
        "weakens",
        "worry",
        "worries",
    }
)
_NEGATORS = frozenset({"not", "no", "never", "without", "unlikely"})


@dataclass(frozen=True)
class SentimentPrediction:
    label: str  # positive | neutral | negative
    confidence: float
    score_positive: float
    score_neutral: float
    score_negative: float

    @property
    def polarity(self) -> float:
        return round(self.score_positive - self.score_negative, 4)


class SentimentAnalyzer(Protocol):
    model_name: str

    def predict_batch(
        self, texts: list[str], *, batch_size: int = 16
    ) -> list[SentimentPrediction]: ...


class LexiconBaselineAnalyzer:
    """Fast, deterministic financial lexicon baseline with 2-token negation window."""

    model_name = "lexicon-baseline-v1"

    def predict_one(self, text: str) -> SentimentPrediction:
        tokens = _WORD_RE.findall(text.lower())
        pos = neg = 0
        for idx, tok in enumerate(tokens):
            negated = any(tokens[j] in _NEGATORS for j in range(max(0, idx - 2), idx))
            if tok in _POSITIVE_WORDS:
                if negated:
                    neg += 1
                else:
                    pos += 1
            elif tok in _NEGATIVE_WORDS:
                if negated:
                    pos += 1
                else:
                    neg += 1

        total = pos + neg
        if total == 0 or pos == neg:
            return SentimentPrediction("neutral", 0.50, 0.25, 0.50, 0.25)

        if pos > neg:
            conf = min(0.95, 0.55 + 0.10 * (pos - neg))
            rem = 1.0 - conf
            return SentimentPrediction(
                "positive",
                round(conf, 4),
                round(conf, 4),
                round(rem * 0.7, 4),
                round(rem * 0.3, 4),
            )
        conf = min(0.95, 0.55 + 0.10 * (neg - pos))
        rem = 1.0 - conf
        return SentimentPrediction(
            "negative",
            round(conf, 4),
            round(rem * 0.3, 4),
            round(rem * 0.7, 4),
            round(conf, 4),
        )

    def predict_batch(
        self, texts: list[str], *, batch_size: int = 16
    ) -> list[SentimentPrediction]:
        return [self.predict_one(t) for t in texts]


class FinBertAnalyzer:
    """Lazy-loading Hugging Face FinBERT sentiment classifier (CPU-friendly)."""

    def __init__(self, model_name: str = "ProsusAI/finbert", *, max_length: int = 256) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self._tokenizer = None
        self._model = None
        self._id2label: dict[int, str] = {}

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self._model.eval()
        self._id2label = {
            int(k): str(v).lower() for k, v in self._model.config.id2label.items()
        }

    def predict_batch(
        self, texts: list[str], *, batch_size: int = 16
    ) -> list[SentimentPrediction]:
        if not texts:
            return []
        import torch

        self._load()
        assert self._tokenizer is not None and self._model is not None

        preds: list[SentimentPrediction] = []
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch = [t[:2000] if t.strip() else " " for t in texts[start : start + batch_size]]
                inputs = self._tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                logits = self._model(**inputs).logits
                probs = torch.softmax(logits, dim=-1).cpu().tolist()
                for row in probs:
                    scores = {"positive": 0.0, "neutral": 0.0, "negative": 0.0}
                    for idx, prob in enumerate(row):
                        lbl = self._id2label.get(idx, "neutral")
                        if lbl in scores:
                            scores[lbl] = float(prob)
                    best_lbl = max(scores, key=lambda k: scores[k])
                    preds.append(
                        SentimentPrediction(
                            label=best_lbl,
                            confidence=round(scores[best_lbl], 4),
                            score_positive=round(scores["positive"], 4),
                            score_neutral=round(scores["neutral"], 4),
                            score_negative=round(scores["negative"], 4),
                        )
                    )
        return preds


def extract_entity_clause(
    text: str, mention_text: str, *, fallback_snippet: str
) -> str:
    """Return the narrowest sentence/contrastive clause containing mention_text.

    Splitting on contrastive markers ('while', 'whereas', 'however', 'but', ...)
    prevents assigning the same sentiment to both companies in sentences like:
    'Company A gains market share while Company B faces declining sales.'
    """
    target = mention_text.strip()
    if not text.strip() or not target:
        return fallback_snippet

    pat = re.compile(rf"(?<!\w){re.escape(target)}(?!\w)", re.IGNORECASE)
    for sentence in _SENTENCE_SPLIT_RE.split(text):
        if not pat.search(sentence):
            continue
        clauses = _CONTRAST_SPLIT_RE.split(sentence)
        for clause in clauses:
            cleaned = clause.strip(" ,;:-")
            if cleaned and pat.search(cleaned):
                return cleaned
        return sentence.strip()
    return fallback_snippet
