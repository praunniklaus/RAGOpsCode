"""
Shared utilities for RAG evaluation harnesses.

Imported by app/eval.py, app/ragas_eval.py, and app/chunking_eval.py.
This module must import quickly — no heavy dependencies at module level.
"""

from __future__ import annotations

from pathlib import Path


def retrieval_hit(retrieved: list[str], expected: list[str]) -> bool | None:
    """True if any expected source appears in retrieved sources.

    Normalises both sides to lowercase stems (no path prefix, no extension)
    so that 'data/EU_AI_Act.pdf' and 'EU_AI_Act' compare equal.
    Returns None if expected is empty.
    """
    if not expected:
        return None
    retrieved_stems = {Path(s).stem.lower() for s in retrieved}
    return any(Path(e).stem.lower() in retrieved_stems for e in expected)


class AppEmbeddingsAdapter:
    """Routes RAGAS embedding calls through the app.embedding singleton.

    Avoids loading a second SentenceTransformer instance — reuses the
    model that is already loaded for retrieval.
    """

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        from app.embedding import embed_texts
        return embed_texts(texts).tolist()

    def embed_query(self, text: str) -> list[float]:
        from app.embedding import embed_query as _eq
        return _eq(text).tolist()
