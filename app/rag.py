"""
RAG orchestration layer: retrieval → context building → generation → grounded answer.
"""

from __future__ import annotations

import logging
import time
from typing import List

from app.config import cfg
from app.llm import generate_answer, is_api_key_available
from app.models import RagAnswer, SearchResult
from app.query_normalizer import normalize_query
from app.search import search

logger = logging.getLogger(__name__)

_REFUSAL = (
    "I could not find enough relevant information in the provided documents to answer this question reliably. "
    "Try rephrasing the query, citing a section or article number, or adjusting the search parameters."
)


def answer_question(
    question: str,
    top_k: int | None = None,
    score_threshold: float | None = None,
    collection_name: str | None = None,
    session_id: str | None = None,
) -> RagAnswer:
    """Full RAG pipeline: validate → retrieve → build context → generate → return RagAnswer.

    Falls back to retrieval-only mode (no LLM call) when the configured provider API key is absent,
    so the app remains useful even without an API key.
    collection_name selects which Qdrant collection to search (defaults to cfg.collection_name).
    session_id selects which Qdrant instance to query (defaults to active session).
    """
    question = question.strip()
    if not question:
        raise ValueError("Question must not be empty.")

    k = top_k or cfg.default_top_k
    threshold = score_threshold if score_threshold is not None else cfg.score_threshold
    start = time.perf_counter()

    # Normalize query for regulatory documents (expands section references)
    normalized = normalize_query(question)
    search_query = normalized.normalized_query

    # Retrieve
    results = search(search_query, top_k=k, score_threshold=threshold, collection_name=collection_name, session_id=session_id)
    threshold_fallback_used = False

    # Dense retrieval on ad-hoc user documents can produce useful low-score hits
    # even when the configured threshold is too strict. Retry once without the
    # threshold instead of returning an empty result set immediately.
    if not results and threshold > 0:
        results = search(question, top_k=k, score_threshold=0.0, collection_name=collection_name, session_id=session_id)
        threshold_fallback_used = bool(results)

    if not results:
        latency_ms = int((time.perf_counter() - start) * 1000)
        return RagAnswer(
            question=question,
            answer=_REFUSAL,
            contexts=[],
            citations=[],
            metadata={
                "retrieval_top_k": k,
                "score_threshold": threshold,
                "context_chars": 0,
                "context_chunks_used": 0,
                "context_chunks_dropped": 0,
                "model": cfg.llm_model,
                "latency_ms": latency_ms,
                "retrieval_only": False,
                "threshold_fallback_used": False,
                "effective_score_threshold": threshold,
            },
        )

    # Build context window
    context_blocks, n_context_dropped = format_context_for_prompt(results)
    context_chars = sum(len(b) for b in context_blocks)
    citations = extract_citations(results)

    # Generate (or fall back to retrieval-only)
    if not is_api_key_available():
        logger.warning("Configured LLM API key not set — returning retrieval-only response.")
        answer = (
            "[Retrieval-only mode: set the configured LLM API key in .env to enable generated answers.]"
        )
        retrieval_only = True
    else:
        answer = generate_answer(question, context_blocks)
        retrieval_only = False

    latency_ms = int((time.perf_counter() - start) * 1000)

    return RagAnswer(
        question=question,
        answer=answer,
        contexts=results,
        citations=citations,
        metadata={
            "retrieval_top_k": k,
            "score_threshold": threshold,
            "context_chars": context_chars,
            "context_chunks_used": len(context_blocks),
            "context_chunks_dropped": n_context_dropped,
            "model": cfg.llm_model,
            "latency_ms": latency_ms,
            "retrieval_only": retrieval_only,
            "threshold_fallback_used": threshold_fallback_used,
            "effective_score_threshold": 0.0 if threshold_fallback_used else threshold,
            "query_normalized": normalized.expanded_sections or None,  # None if no changes
        },
    )


def format_context_for_prompt(
    results: List[SearchResult],
) -> tuple[List[str], int]:
    """Formats SearchResults into numbered context blocks capped at MAX_CONTEXT_CHARS.

    Each block:
        [N] Source: <file>, page <N>, score <score>
        <text>

    Returns:
        (context_blocks, n_dropped) where n_dropped is the number of results
        that were excluded because they would have exceeded the character cap.
    """
    blocks: List[str] = []
    char_count = 0

    for i, r in enumerate(results, 1):
        block = f"[{i}] Source: {r.source}, page {r.page}, score {r.score:.4f}\n{r.text}"
        if char_count + len(block) > cfg.max_context_chars and blocks:
            # Always include at least one block
            break
        blocks.append(block)
        char_count += len(block)

    n_dropped = len(results) - len(blocks)
    return blocks, n_dropped


def extract_citations(results: List[SearchResult]) -> List[str]:
    """Returns deduplicated 'source, p.page' citation strings in retrieval order."""
    seen: set[str] = set()
    citations: List[str] = []
    for r in results:
        cit = f"{r.source}, p.{r.page}"
        if cit not in seen:
            seen.add(cit)
            citations.append(cit)
    return citations
