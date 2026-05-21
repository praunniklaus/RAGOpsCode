"""Tests for semantic + lexical fallback search behaviour."""

from __future__ import annotations

from types import SimpleNamespace

from app.search import search


class _FakeClient:
    def __init__(self, semantic_points, scroll_points):
        self._semantic_points = semantic_points
        self._scroll_points = scroll_points

    def query_points(self, **kwargs):
        return SimpleNamespace(points=self._semantic_points)

    def collection_exists(self, name):
        return True

    def scroll(self, **kwargs):
        return self._scroll_points, None


def _point(score: float, payload: dict):
    return SimpleNamespace(score=score, payload=payload)


def test_lexical_fallback_finds_exact_phrase(monkeypatch):
    semantic_points = []
    scroll_points = [
        _point(
            0.0,
            {
                "source": "main.pdf",
                "page": 1,
                "chunk_index": 0,
                "text": "Walter Benjamin wrote about technical reproducibility.",
                "fingerprint": "main10",
            },
        )
    ]
    monkeypatch.setattr("app.search.embed_query", lambda q: SimpleNamespace(tolist=lambda: [0.1, 0.2]))
    monkeypatch.setattr("app.search.get_client", lambda session_id=None: _FakeClient(semantic_points, scroll_points))

    results = search("Walter Benjamin", top_k=5, score_threshold=0.3, collection_name="user_uploads")

    assert len(results) == 1
    assert results[0].source == "main.pdf"
    assert results[0].page == 1
    assert results[0].score == 0.65


def test_lexical_match_can_outrank_low_semantic_hit(monkeypatch):
    semantic_points = [
        _point(
            0.21,
            {
                "source": "main.pdf",
                "page": 1,
                "chunk_index": 0,
                "text": "Walter Benjamin discussed aura.",
                "fingerprint": "main10",
            },
        ),
        _point(
            0.32,
            {
                "source": "other.pdf",
                "page": 2,
                "chunk_index": 0,
                "text": "General media theory notes.",
                "fingerprint": "other20",
            },
        ),
    ]
    scroll_points = [
        _point(
            0.0,
            {
                "source": "main.pdf",
                "page": 1,
                "chunk_index": 0,
                "text": "Walter Benjamin discussed aura.",
                "fingerprint": "main10",
            },
        )
    ]
    monkeypatch.setattr("app.search.embed_query", lambda q: SimpleNamespace(tolist=lambda: [0.1, 0.2]))
    monkeypatch.setattr("app.search.get_client", lambda session_id=None: _FakeClient(semantic_points, scroll_points))

    results = search("Walter Benjamin", top_k=5, score_threshold=0.0, collection_name="user_uploads")

    assert len(results) == 2
    assert results[0].source == "main.pdf"
    assert results[0].score == 0.65
