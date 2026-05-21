"""
Semantic search over the Qdrant collection.

Usage:
    python -m app.search "What does Article 22 require?" --top-k 5
    python -m app.search "Summarize the retention obligations" --top-k 3 --score-threshold 0.3
"""

from __future__ import annotations

import argparse
import logging
import re
from typing import List

from app.config import cfg
from app.models import compute_fingerprint
from app.embedding import embed_query
from app.models import SearchResult
from app.vector_store import get_client

logger = logging.getLogger(__name__)


def _normalise_for_keyword_match(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def _lexical_score(query: str, text: str) -> float:
    """Returns a simple keyword-match score for exact phrases and substrings."""
    query_norm = _normalise_for_keyword_match(query)
    text_norm = _normalise_for_keyword_match(text)
    if not query_norm or not text_norm:
        return 0.0

    query_fp = compute_fingerprint(query_norm)
    text_fp = compute_fingerprint(text_norm)

    if query_fp and query_fp in text_fp:
        return 0.65   # same tier as a strong semantic hit
    if query_norm in text_norm:
        return 0.55   # same tier as a decent semantic hit

    return 0.0


def _lexical_search(
    query: str,
    top_k: int,
    collection_name: str,
    session_id: str | None = None,
) -> List[SearchResult]:
    """Scans stored chunk text for exact/substring matches as a fallback."""
    # Skip the expensive full-table scan for long natural-language queries.
    # Substring matching is only useful for short named-entity lookups.
    query_words = query.strip().split()
    if len(query_words) > 4 or len(query.strip()) < 3:
        return []

    client = get_client(session_id=session_id)
    if not client.collection_exists(collection_name):
        return []

    matches: List[SearchResult] = []
    offset = None

    while True:
        records, next_offset = client.scroll(
            collection_name=collection_name,
            with_payload=["source", "page", "chunk_index", "text", "fingerprint"],
            with_vectors=False,
            limit=500,
            offset=offset,
        )

        for point in records:
            payload = point.payload or {}
            text = payload.get("text", "")
            score = _lexical_score(query, text)
            if score <= 0:
                continue

            matches.append(
                SearchResult(
                    score=score,
                    source=payload.get("source", "unknown"),
                    page=payload.get("page", 0),
                    chunk_index=payload.get("chunk_index", 0),
                    text=text,
                    fingerprint=payload.get("fingerprint", ""),
                )
            )

        offset = next_offset
        if offset is None:
            break

    matches.sort(key=lambda r: (r.score, len(r.text)), reverse=True)
    return matches[:top_k]


def _merge_results(semantic: List[SearchResult], lexical: List[SearchResult], top_k: int) -> List[SearchResult]:
    merged: dict[tuple[str, int, int, str], SearchResult] = {}

    for result in semantic + lexical:
        key = (result.source, result.page, result.chunk_index, result.fingerprint)
        existing = merged.get(key)
        if existing is None or result.score > existing.score:
            merged[key] = result

    return sorted(merged.values(), key=lambda r: r.score, reverse=True)[:top_k]


def search(
    query: str,
    top_k: int | None = None,
    score_threshold: float | None = None,
    collection_name: str | None = None,
    session_id: str | None = None,
) -> List[SearchResult]:
    """Embeds query and retrieves the top-k most similar chunks from Qdrant.

    Over-fetches by 3× before deduplication so the final list always has
    up to top_k unique results even if the raw ANN results contain duplicates.
    Results are sorted by descending cosine similarity score.
    collection_name defaults to cfg.collection_name when not specified.
    session_id determines which Qdrant instance to query (defaults to active session).
    """
    k = top_k or cfg.default_top_k
    threshold = score_threshold if score_threshold is not None else cfg.score_threshold
    name = collection_name or cfg.collection_name

    query_vector = embed_query(query)
    client = get_client(session_id=session_id)

    response = client.query_points(
        collection_name=name,
        query=query_vector.tolist(),
        limit=k * 3,  # over-fetch to absorb duplicates
        score_threshold=threshold if threshold > 0 else None,
        with_payload=True,
    )

    results: List[SearchResult] = []
    seen: set[str] = set()

    for hit in response.points:
        payload = hit.payload or {}
        fingerprint = payload.get("fingerprint", "")

        if fingerprint and fingerprint in seen:
            continue
        if fingerprint:
            seen.add(fingerprint)

        results.append(
            SearchResult(
                score=round(hit.score, 4),
                source=payload.get("source", "unknown"),
                page=payload.get("page", 0),
                chunk_index=payload.get("chunk_index", 0),
                text=payload.get("text", ""),
                fingerprint=fingerprint,
            )
        )

        if len(results) >= k:
            break

    lexical_results = _lexical_search(query, top_k=k, collection_name=name, session_id=session_id)
    return _merge_results(sorted(results, key=lambda r: r.score, reverse=True), lexical_results, k)


def _print_results(results: List[SearchResult]) -> None:
    if not results:
        print("No results found.")
        return
    for i, r in enumerate(results, 1):
        print(f"\n{'─' * 60}")
        print(f"#{i}  Score: {r.score:.4f}  |  {r.source}  |  Page {r.page}")
        print(f"{'─' * 60}")
        preview = r.text[:400] + ("..." if len(r.text) > 400 else "")
        print(preview)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)

    parser = argparse.ArgumentParser(description="Semantic search over indexed PDFs")
    parser.add_argument("query", nargs="+", help="Search query")
    parser.add_argument("--top-k", type=int, default=cfg.default_top_k)
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=None,
        help="Minimum similarity score (overrides config default)",
    )
    args = parser.parse_args()

    query_str = " ".join(args.query)
    print(f"\nSearching for: '{query_str}'  (top {args.top_k})\n")
    hits = search(query_str, top_k=args.top_k, score_threshold=args.score_threshold)
    _print_results(hits)
