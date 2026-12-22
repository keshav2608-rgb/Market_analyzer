"""Evidence-span entity extraction (verified alias/ticker matcher + spaCy NER) & event rules."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from app.entities.registry import CompanySpec, EntityRegistry

EVENT_CLASSIFIER_VERSION = "rule-v1"

# Financial context words used to guard ambiguous company names (e.g. "Apple", "Oracle", "Intel").
_FINANCE_CONTEXT_RE = re.compile(
    r"\b(stock|stocks|share|shares|earnings|quarter|q[1-4]|revenue|profit|ipo|sec|sebi|rbi|"
    r"market|markets|nasdaq|nyse|nse|bse|investor|investors|dividend|bond|bonds|rating|ceo|"
    r"chip|chips|ai|bank|banking|deal|acquisition|billion|million|crore|lakh|percent|%|"
    r"guidance|rally|selloff|falls?|drops?|surges?|gains?|downgrade|upgrade|stake|fund|backed|"
    r"valuation|results?|forecast|trade|export|tariff|policy|rate|fed|fomc|company|corp|inc|ltd)\b",
    re.IGNORECASE,
)

# Explicit event classification rules: (event_type, confidence, compiled regex)
_EVENT_RULES: list[tuple[str, float, re.Pattern[str]]] = [
    (
        "monetary_policy",
        0.90,
        re.compile(
            r"\b(repo rate|monetary policy|fomc|interest rate[s]?|rate cut|rate hike|"
            r"federal funds|central bank|mpc|liquidity|treasury|government securities)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "regulatory_action",
        0.88,
        re.compile(
            r"\b(sebi|sec charges|enforcement|recovery proceeding|release order|compliance|"
            r"disclosure norm[s]?|circular|direction[s]?|penalty|ban|probe|investigation|"
            r"export curb[s]?|export control[s]?|export restriction[s]?|"
            r"violation[s]?|overhaul[s]?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "ipo_listing",
        0.90,
        re.compile(
            r"\b(ipo|initial public offering|sme ipo|subscription[s]?|allotment|listing|"
            r"drhp|public issue)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "earnings",
        0.90,
        re.compile(
            r"\b(earnings|q[1-4]\s+(?:results?|profit|revenue)|quarterly results?|"
            r"net profit|eps|guidance|operating margin|fiscal year)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "credit_rating",
        0.90,
        re.compile(
            r"\b(credit rating|downgrade[ds]?|upgrade[ds]?|s&p\s+(?:cut|downgrade|rating)|"
            r"moody'?s|fitch|outlook cut)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "ma_deal",
        0.85,
        re.compile(
            r"\b(acquir(?:es?|ed|ing)|acquisition|merger|stake sale|buyout|joint venture|"
            r"invest(?:s|ed|ing)?\s+(?:in|\$)|deal activity)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "dividend_corporate_action",
        0.88,
        re.compile(
            r"\b(dividend|buyback|stock split|bonus share[s]?|record date|rights issue|"
            r"distribution)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "leadership_governance",
        0.82,
        re.compile(
            r"\b(ceo|cfo|chief executive|board accountability|succession|resign[s|ed]?|"
            r"appoint[s|ed]?|shareholder push|founder|year-end email|holiday letter)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "trade_tariff",
        0.85,
        re.compile(
            r"\b(tariff[s]?|trade deal[s]?|section 301|duties|sanction[s]?|bilateral trade)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "macro_data",
        0.85,
        re.compile(
            r"\b(cpi|inflation|consumer prices?|gdp|payroll[s]?|unemployment|crude oil|"
            r"rupee|forex|bond yield[s]?|fiscal deficit)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "market_move",
        0.75,
        re.compile(
            r"\b(sensex|nifty|nasdaq|s&p 500|dow jones|selloff|rally|falls?\s+\d|"
            r"drops?\s+\d|surges?\s+\d|slides?|sinks?\s+\d|crashing)\b",
            re.IGNORECASE,
        ),
    ),
]


@dataclass(frozen=True)
class ExtractedEntity:
    company_id: str | None
    entity_type: str  # company | regulator | institution | country | person | org_unmapped
    entity_text: str
    normalized_name: str
    ticker_symbol: str | None
    exchange: str | None
    sector_id: str | None
    country: str | None
    source_field: str
    start_char: int
    end_char: int
    evidence_text: str
    match_method: str
    confidence: float


@dataclass(frozen=True)
class ExtractedEvent:
    event_type: str
    source_field: str
    start_char: int
    end_char: int
    evidence_text: str
    confidence: float
    classifier_version: str = EVENT_CLASSIFIER_VERSION


def _snippet(text: str, start: int, end: int, radius: int = 45) -> str:
    lo = max(0, start - radius)
    hi = min(len(text), end + radius)
    return text[lo:hi].strip()


def _has_finance_context(text: str, start: int, end: int) -> bool:
    window = text[max(0, start - 80) : min(len(text), end + 80)]
    return bool(_FINANCE_CONTEXT_RE.search(window))


class FinancialEntityExtractor:
    """Combines verified alias/ticker matching with optional spaCy NER."""

    def __init__(
        self,
        registry: EntityRegistry,
        *,
        spacy_nlp: Any | None = None,
    ) -> None:
        self.registry = registry
        self._nlp = spacy_nlp
        self._compiled_aliases: list[tuple[re.Pattern[str], CompanySpec, bool]] = []
        self._ticker_patterns: list[tuple[re.Pattern[str], CompanySpec, str, str]] = []

        # Sort longer aliases first so "Bank of America" wins over shorter substrings.
        alias_entries: list[tuple[int, re.Pattern[str], CompanySpec, bool]] = []
        for comp in registry.companies:
            for al in comp.aliases:
                flags = 0 if al.case_sensitive else re.IGNORECASE
                pattern = re.compile(rf"(?<!\w){re.escape(al.alias)}(?!\w)", flags)
                alias_entries.append((len(al.alias), pattern, comp, al.is_ambiguous))
            for tk in comp.tickers:
                # Match explicit $NVDA or (NASDAQ: NVDA) / (NSE: RELIANCE) forms only —
                # prevents matching short tickers like "V", "MA", "MS", "LT", "MU" in prose!
                tk_pat = re.compile(
                    rf"(?:\${re.escape(tk.symbol)}(?!\w))|"
                    rf"(?:\b(?:{re.escape(tk.exchange)})\s*:\s*{re.escape(tk.symbol)}(?!\w))"
                )
                self._ticker_patterns.append((tk_pat, comp, tk.symbol, tk.exchange))

        alias_entries.sort(key=lambda x: x[0], reverse=True)
        self._compiled_aliases = [(p, c, amb) for _l, p, c, amb in alias_entries]

    def extract_entities_from_text(self, text: str, *, source_field: str) -> list[ExtractedEntity]:
        if not text.strip():
            return []

        results: list[ExtractedEntity] = []
        claimed_spans: list[tuple[int, int]] = []
        seen_company_ids: set[str] = set()

        def _overlaps(start: int, end: int) -> bool:
            return any(not (end <= cs or start >= ce) for cs, ce in claimed_spans)

        # 1. Explicit ticker forms ($NVDA, NASDAQ: NVDA, NSE: RELIANCE)
        for pattern, comp, symbol, exchange in self._ticker_patterns:
            match = pattern.search(text)
            if not match:
                continue
            s, e = match.span()
            if _overlaps(s, e):
                continue
            claimed_spans.append((s, e))
            seen_company_ids.add(comp.company_id)
            results.append(
                ExtractedEntity(
                    company_id=comp.company_id,
                    entity_type=comp.entity_type,
                    entity_text=match.group(0),
                    normalized_name=comp.canonical_name,
                    ticker_symbol=symbol,
                    exchange=exchange,
                    sector_id=comp.sector_id,
                    country=comp.country,
                    source_field=source_field,
                    start_char=s,
                    end_char=e,
                    evidence_text=_snippet(text, s, e),
                    match_method="explicit_ticker",
                    confidence=0.98,
                )
            )

        # 2. Verified company/regulator aliases with ambiguity guard
        for pattern, comp, is_ambiguous in self._compiled_aliases:
            for match in pattern.finditer(text):
                s, e = match.span()
                if _overlaps(s, e):
                    continue
                if is_ambiguous and not _has_finance_context(text, s, e):
                    continue
                claimed_spans.append((s, e))
                if comp.company_id in seen_company_ids:
                    continue
                primary = comp.primary_ticker
                seen_company_ids.add(comp.company_id)
                results.append(
                    ExtractedEntity(
                        company_id=comp.company_id,
                        entity_type=comp.entity_type,
                        entity_text=match.group(0),
                        normalized_name=comp.canonical_name,
                        ticker_symbol=primary.symbol if primary else None,
                        exchange=primary.exchange if primary else None,
                        sector_id=comp.sector_id,
                        country=comp.country,
                        source_field=source_field,
                        start_char=s,
                        end_char=e,
                        evidence_text=_snippet(text, s, e),
                        match_method=(
                            "verified_alias_guarded" if is_ambiguous else "verified_alias"
                        ),
                        confidence=0.85 if is_ambiguous else 0.94,
                    )
                )

        # 3. Optional spaCy NER for countries (GPE), people (PERSON), and unmapped orgs (ORG)
        if self._nlp is not None:
            doc = self._nlp(text)
            seen_spacy: set[tuple[str, str]] = set()
            for ent in doc.ents:
                label = ent.label_
                if label not in {"GPE", "PERSON", "ORG"}:
                    continue
                s, e = ent.start_char, ent.end_char
                if _overlaps(s, e):
                    continue
                ent_text = ent.text.strip()
                if len(ent_text) < 2:
                    continue
                if label == "GPE":
                    mapped_type = "country"
                    country_val: str | None = ent_text
                elif label == "PERSON":
                    mapped_type = "person"
                    country_val = None
                else:
                    mapped_type = "org_unmapped"
                    country_val = None
                dedup_key = (mapped_type, ent_text.lower())
                if dedup_key in seen_spacy:
                    continue
                seen_spacy.add(dedup_key)
                results.append(
                    ExtractedEntity(
                        company_id=None,
                        entity_type=mapped_type,
                        entity_text=ent_text,
                        normalized_name=ent_text,
                        ticker_symbol=None,
                        exchange=None,
                        sector_id=None,
                        country=country_val,
                        source_field=source_field,
                        start_char=s,
                        end_char=e,
                        evidence_text=_snippet(text, s, e),
                        match_method="spacy_ner",
                        confidence=0.65,
                    )
                )

        return results

    def extract_article_entities(self, title: str, content: str) -> list[ExtractedEntity]:
        """Extract from title first, then content; avoid duplicating identical resolved IDs."""
        entities = self.extract_entities_from_text(title, source_field="title")
        seen_resolved = {e.company_id for e in entities if e.company_id is not None}
        seen_ner = {
            (e.entity_type, e.normalized_name.lower()) for e in entities if not e.company_id
        }

        for ent in self.extract_entities_from_text(content, source_field="content"):
            if ent.company_id is not None:
                if ent.company_id in seen_resolved:
                    continue
                seen_resolved.add(ent.company_id)
            else:
                key = (ent.entity_type, ent.normalized_name.lower())
                if key in seen_ner:
                    continue
                seen_ner.add(key)
            entities.append(ent)
        return entities


def classify_events(title: str, content: str) -> list[ExtractedEvent]:
    """Classify financial event categories with verbatim evidence spans."""
    found: list[ExtractedEvent] = []
    for event_type, confidence, pattern in _EVENT_RULES:
        match = pattern.search(title)
        if match:
            s, e = match.span()
            found.append(
                ExtractedEvent(
                    event_type=event_type,
                    source_field="title",
                    start_char=s,
                    end_char=e,
                    evidence_text=_snippet(title, s, e),
                    confidence=confidence,
                )
            )
            continue
        match = pattern.search(content)
        if match:
            s, e = match.span()
            found.append(
                ExtractedEvent(
                    event_type=event_type,
                    source_field="content",
                    start_char=s,
                    end_char=e,
                    evidence_text=_snippet(content, s, e),
                    confidence=round(confidence - 0.08, 2),
                )
            )
    return found


def load_spacy_model(model_name: str = "en_core_web_sm") -> Any:
    """Load an installed spaCy model with a clear error message if missing."""
    import spacy

    return spacy.load(model_name)
