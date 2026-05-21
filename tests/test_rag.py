"""Tests for RAG orchestration, prompt formatting, and graceful error handling."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from app.models import RagAnswer, SearchResult
from app.rag import answer_question, extract_citations, format_context_for_prompt


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _result(
    source: str = "lecture.pdf",
    page: int = 1,
    score: float = 0.8,
    text: str = "Sample lecture content.",
    chunk_index: int = 0,
) -> SearchResult:
    return SearchResult(
        source=source,
        page=page,
        chunk_index=chunk_index,
        text=text,
        score=score,
        fingerprint=f"{source}{page}{chunk_index}",
    )


# ---------------------------------------------------------------------------
# format_context_for_prompt
# ---------------------------------------------------------------------------

class TestFormatContextForPrompt:
    def test_includes_source_and_page(self):
        results = [_result(source="mlops.pdf", page=7)]
        blocks, _ = format_context_for_prompt(results)
        assert len(blocks) == 1
        assert "mlops.pdf" in blocks[0]
        assert "7" in blocks[0]

    def test_includes_score(self):
        results = [_result(score=0.7654)]
        blocks, _ = format_context_for_prompt(results)
        assert "0.7654" in blocks[0]

    def test_includes_text(self):
        results = [_result(text="Backpropagation is a key algorithm.")]
        blocks, _ = format_context_for_prompt(results)
        assert "Backpropagation is a key algorithm." in blocks[0]

    def test_numbered_blocks(self):
        results = [_result(source="a.pdf"), _result(source="b.pdf", page=2)]
        blocks, _ = format_context_for_prompt(results)
        assert blocks[0].startswith("[1]")
        assert blocks[1].startswith("[2]")

    def test_respects_max_context_chars(self, monkeypatch):
        from app import config as app_config
        monkeypatch.setattr(app_config.cfg, "max_context_chars", 60)
        # First block will just fit; second would exceed the limit
        results = [
            _result(source="a.pdf", text="x" * 30),
            _result(source="b.pdf", text="y" * 30),
        ]
        blocks, n_dropped = format_context_for_prompt(results)
        assert len(blocks) == 1
        assert n_dropped == 1

    def test_always_returns_at_least_one_block(self, monkeypatch):
        from app import config as app_config
        monkeypatch.setattr(app_config.cfg, "max_context_chars", 1)  # impossibly small
        results = [_result()]
        blocks, n_dropped = format_context_for_prompt(results)
        assert len(blocks) >= 1
        assert n_dropped == 0


# ---------------------------------------------------------------------------
# extract_citations
# ---------------------------------------------------------------------------

class TestExtractCitations:
    def test_basic_citation_format(self):
        results = [_result(source="slides.pdf", page=3)]
        cits = extract_citations(results)
        assert cits == ["slides.pdf, p.3"]

    def test_deduplicates_same_source_and_page(self):
        results = [
            _result(source="file.pdf", page=3, chunk_index=0),
            _result(source="file.pdf", page=3, chunk_index=1),
        ]
        cits = extract_citations(results)
        assert cits.count("file.pdf, p.3") == 1

    def test_different_pages_give_separate_citations(self):
        results = [
            _result(source="file.pdf", page=3),
            _result(source="file.pdf", page=5),
        ]
        cits = extract_citations(results)
        assert len(cits) == 2
        assert "file.pdf, p.3" in cits
        assert "file.pdf, p.5" in cits

    def test_preserves_order(self):
        results = [
            _result(source="b.pdf", page=1),
            _result(source="a.pdf", page=1),
        ]
        cits = extract_citations(results)
        assert cits[0].startswith("b.pdf")
        assert cits[1].startswith("a.pdf")


# ---------------------------------------------------------------------------
# answer_question
# ---------------------------------------------------------------------------

class TestAnswerQuestion:
    def test_raises_on_empty_question(self):
        with pytest.raises(ValueError, match="empty"):
            answer_question("")

    def test_raises_on_whitespace_only_question(self):
        with pytest.raises(ValueError):
            answer_question("   ")

    def test_handles_empty_retrieval_gracefully(self):
        with patch("app.rag.search", return_value=[]):
            result = answer_question("What is MLOps?")
        assert isinstance(result, RagAnswer)
        assert result.contexts == []
        assert result.citations == []
        assert "could not find" in result.answer.lower()

    def test_empty_retrieval_metadata_has_expected_keys(self):
        with patch("app.rag.search", return_value=[]):
            result = answer_question("test")
        assert "latency_ms" in result.metadata
        assert "score_threshold" in result.metadata
        assert result.metadata["context_chars"] == 0
        assert "context_chunks_used" in result.metadata
        assert "context_chunks_dropped" in result.metadata
        assert result.metadata["context_chunks_dropped"] >= 0
        assert result.metadata["threshold_fallback_used"] is False
        assert result.metadata["effective_score_threshold"] == result.metadata["score_threshold"]

    def test_retrieval_only_mode_without_api_key(self):
        mock_results = [_result()]
        with (
            patch("app.rag.search", return_value=mock_results),
            patch("app.rag.is_api_key_available", return_value=False),
        ):
            result = answer_question("What is MLOps?")
        assert result.metadata["retrieval_only"] is True
        assert len(result.contexts) == 1

    def test_full_rag_path_with_mocked_llm(self):
        mock_results = [_result(source="mlops.pdf", page=7)]
        with (
            patch("app.rag.search", return_value=mock_results),
            patch("app.rag.is_api_key_available", return_value=True),
            patch(
                "app.rag.generate_answer",
                return_value="MLOps integrates ML with DevOps [mlops.pdf p.7].",
            ),
        ):
            result = answer_question("What is MLOps?")
        assert isinstance(result, RagAnswer)
        assert result.metadata["retrieval_only"] is False
        assert "mlops.pdf, p.7" in result.citations
        assert result.metadata["latency_ms"] >= 0
        assert "context_chunks_used" in result.metadata
        assert "context_chunks_dropped" in result.metadata
        assert result.metadata["context_chunks_dropped"] >= 0

    def test_citations_derived_from_contexts(self):
        mock_results = [
            _result(source="a.pdf", page=1),
            _result(source="b.pdf", page=2, chunk_index=1),
        ]
        with (
            patch("app.rag.search", return_value=mock_results),
            patch("app.rag.is_api_key_available", return_value=False),
        ):
            result = answer_question("Test question?")
        assert "a.pdf, p.1" in result.citations
        assert "b.pdf, p.2" in result.citations

    def test_retries_without_threshold_when_initial_search_is_empty(self):
        mock_results = [_result(source="notes.pdf", page=4, score=0.21)]
        with (
            patch("app.rag.search", side_effect=[[], mock_results]) as mock_search,
            patch("app.rag.is_api_key_available", return_value=False),
        ):
            result = answer_question("Walter Benjamin", score_threshold=0.3)
        assert len(result.contexts) == 1
        assert result.contexts[0].source == "notes.pdf"
        assert result.metadata["threshold_fallback_used"] is True
        assert result.metadata["effective_score_threshold"] == 0.0
        assert mock_search.call_count == 2
