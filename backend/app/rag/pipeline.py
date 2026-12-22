"""End-to-end grounded RAG QA runner with citation checks & retrieval logging."""

from __future__ import annotations

import time
from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.database.models import RetrievalLog, utc_now
from app.rag.llm import (
    ABSTAIN_MESSAGE,
    LLMClient,
    LLMUnavailableError,
    OllamaClient,
    OpenAICompatibleClient,
)
from app.rag.prompts import (
    SYSTEM_PROMPT,
    EvidenceChunk,
    build_grounded_user_prompt,
    format_citation_block,
    verify_citations,
)
from app.rag.retriever import HybridRetriever, RetrievalFilters


@dataclass(frozen=True)
class RagAnswer:
    question: str
    answer: str
    abstained: bool
    mode: str
    llm_provider: str | None
    llm_model: str | None
    llm_available: bool
    citations: list[EvidenceChunk]
    citation_check: dict[str, object]
    formatted_citations: str
    latency_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


def build_llm_client(settings: Settings) -> LLMClient | None:
    """Instantiate configured LLM client without hardcoding keys."""
    if settings.llm_provider == "openai_compatible" and settings.openai_api_key:
        return OpenAICompatibleClient(
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            timeout_seconds=settings.ollama_timeout_seconds,
        )
    if settings.llm_provider == "ollama":
        return OllamaClient(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
            api_key=settings.ollama_api_key,
            timeout_seconds=settings.ollama_timeout_seconds,
        )
    return None


def answer_question(
    session: Session,
    retriever: HybridRetriever,
    question: str,
    *,
    llm_client: LLMClient | None = None,
    mode: str = "hybrid_rrf",
    top_k: int = 5,
    filters: RetrievalFilters | None = None,
    min_dense_score: float = 0.25,
) -> RagAnswer:
    """Retrieve authentic evidence, call LLM if available, verify citations, and log."""
    t0 = time.perf_counter()
    evidence = retriever.retrieve(question, mode=mode, top_k=top_k, filters=filters)

    insufficient = not evidence or (mode == "dense" and evidence[0].score < min_dense_score)
    llm_available = False
    llm_provider: str | None = None
    llm_model: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None

    if insufficient:
        answer_text = ABSTAIN_MESSAGE
        abstained = True
    elif llm_client is None:
        answer_text = (
            "LLM backend is not configured/running. Returning verified retrieved evidence only:\n\n"
            + format_citation_block(evidence)
        )
        abstained = False
    else:
        llm_provider = llm_client.provider
        llm_model = llm_client.model
        user_prompt = build_grounded_user_prompt(question, evidence)
        try:
            llm_resp = llm_client.generate(SYSTEM_PROMPT, user_prompt)
            answer_text = llm_resp.text or ABSTAIN_MESSAGE
            prompt_tokens = llm_resp.prompt_tokens
            completion_tokens = llm_resp.completion_tokens
            llm_available = True
            abstained = ABSTAIN_MESSAGE.lower() in answer_text.lower()
        except LLMUnavailableError as exc:
            answer_text = (
                f"LLM unavailable ({exc}). Returning verified retrieved evidence only "
                "— no synthetic answer generated:\n\n" + format_citation_block(evidence)
            )
            abstained = False

    check = verify_citations(answer_text, evidence)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    session.add(
        RetrievalLog(
            question=question,
            mode=mode,
            top_k=top_k,
            filters_json={
                "source_ids": filters.source_ids if filters else None,
                "company_ids": filters.company_ids if filters else None,
                "sectors": filters.sectors if filters else None,
                "date_from": filters.date_from if filters else None,
                "date_to": filters.date_to if filters else None,
            },
            retrieved_article_ids=[e.article_id for e in evidence],
            abstained=abstained,
            llm_provider=llm_provider if llm_available else None,
            latency_ms=latency_ms,
            created_at_utc=utc_now(),
        )
    )
    session.commit()

    return RagAnswer(
        question=question,
        answer=answer_text,
        abstained=abstained,
        mode=mode,
        llm_provider=llm_provider,
        llm_model=llm_model,
        llm_available=llm_available,
        citations=evidence,
        citation_check=check,
        formatted_citations=format_citation_block(evidence),
        latency_ms=latency_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )
