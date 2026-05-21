"""
Shared data models for the RAG pipeline.

All pipeline stages exchange these typed records — no ad-hoc dicts.
"""

from __future__ import annotations

import re
import uuid
from typing import Any

from pydantic import BaseModel


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def compute_fingerprint(text: str) -> str:
    """Strips whitespace and punctuation (but preserves digits) for near-duplicate detection."""
    return re.sub(r"[\s\W]+", "", text.lower())


def compute_chunk_id(source: str, page: int, chunk_index: int) -> str:
    """Deterministic UUID5 so re-ingesting the same PDF never creates duplicates."""
    key = f"{source}::{page}::{chunk_index}"
    return str(uuid.uuid5(uuid.NAMESPACE_OID, key))


# ---------------------------------------------------------------------------
# Pipeline records
# ---------------------------------------------------------------------------

class PageRecord(BaseModel):
    """A single extracted page from a PDF."""

    source: str
    page: int
    text: str


class ChunkRecord(BaseModel):
    """A text chunk ready for embedding and vector-store indexing."""

    id: str
    source: str
    page: int
    chunk_index: int
    text: str
    fingerprint: str


class SearchResult(BaseModel):
    """A retrieved chunk with its cosine similarity score."""

    source: str
    page: int
    chunk_index: int
    text: str
    score: float
    fingerprint: str


class RagAnswer(BaseModel):
    """Complete output of one RAG query — answer, grounding contexts, and observability metadata."""

    question: str
    answer: str
    contexts: list[SearchResult]
    citations: list[str]
    metadata: dict[str, Any]
