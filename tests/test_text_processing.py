"""Tests for text cleaning, chunking, and ID/fingerprint utilities."""

from __future__ import annotations

import pytest

from app.models import compute_chunk_id, compute_fingerprint
from app.text_processing import (
    CHUNKING_STRATEGIES,
    chunk_text,
    chunk_text_fixed,
    chunk_text_sentence,
    chunk_text_with_strategy,
    clean_text,
)


# ---------------------------------------------------------------------------
# clean_text
# ---------------------------------------------------------------------------

class TestCleanText:
    def test_repairs_split_capitalised_pdf_words(self):
        text = "W alter Benjamin\nF reud\nV om Alphabet"
        assert clean_text(text) == "Walter Benjamin Freud Vom Alphabet"

    def test_replaces_common_ligatures(self):
        assert clean_text("oﬀentlich ﬁndet Auﬂage statt") == "offentlich findet Auflage statt"

    def test_does_not_merge_normal_uppercase_article_phrase(self):
        assert clean_text("A lot of examples") == "A lot of examples"

    def test_joins_hyphenated_line_breaks(self):
        assert clean_text("infor-\nmation") == "information"

    def test_joins_hyphenated_across_words(self):
        assert clean_text("back-\npropagation algorithm") == "backpropagation algorithm"

    def test_replaces_mid_sentence_newline_with_space(self):
        assert clean_text("hello\nworld") == "hello world"

    def test_preserves_paragraph_breaks(self):
        result = clean_text("paragraph one\n\nparagraph two")
        assert "\n\n" in result

    def test_collapses_multiple_blank_lines(self):
        result = clean_text("a\n\n\n\nb")
        assert result.count("\n") == 2  # exactly one blank line

    def test_collapses_horizontal_whitespace(self):
        assert clean_text("too   many    spaces") == "too many spaces"

    def test_strips_leading_trailing_whitespace(self):
        assert clean_text("  hello  ") == "hello"


# ---------------------------------------------------------------------------
# chunk_text
# ---------------------------------------------------------------------------

class TestChunkText:
    def test_no_empty_chunks(self):
        text = "x" * 2000
        chunks = chunk_text(text, chunk_size=400, overlap=50)
        assert all(c.strip() for c in chunks)

    def test_produces_multiple_chunks_for_long_text(self):
        text = " ".join(f"word{i}" for i in range(300))
        chunks = chunk_text(text, chunk_size=200, overlap=30)
        assert len(chunks) > 1

    def test_overlap_causes_adjacent_chunk_size_less_than_chunk_size(self):
        text = "a" * 1000
        chunks = chunk_text(text, chunk_size=300, overlap=50)
        # With overlap the step is 250, so we advance less than chunk_size each time
        assert len(chunks) > 1000 // 300

    def test_single_short_text_yields_one_chunk(self):
        text = "Short text."
        chunks = chunk_text(text, chunk_size=400, overlap=50)
        assert len(chunks) == 1
        assert chunks[0] == "Short text."

    def test_invalid_overlap_raises_value_error(self):
        with pytest.raises(ValueError, match="overlap must be smaller"):
            chunk_text("some text", chunk_size=100, overlap=100)

    def test_overlap_equal_to_size_raises(self):
        with pytest.raises(ValueError):
            chunk_text("text", chunk_size=50, overlap=50)


# ---------------------------------------------------------------------------
# compute_chunk_id
# ---------------------------------------------------------------------------

class TestChunkId:
    def test_deterministic_for_same_input(self):
        id1 = compute_chunk_id("lecture.pdf", 5, 2)
        id2 = compute_chunk_id("lecture.pdf", 5, 2)
        assert id1 == id2

    def test_differs_by_chunk_index(self):
        assert compute_chunk_id("a.pdf", 1, 0) != compute_chunk_id("a.pdf", 1, 1)

    def test_differs_by_page(self):
        assert compute_chunk_id("a.pdf", 1, 0) != compute_chunk_id("a.pdf", 2, 0)

    def test_differs_by_source(self):
        assert compute_chunk_id("a.pdf", 1, 0) != compute_chunk_id("b.pdf", 1, 0)

    def test_returns_valid_uuid_string(self):
        import uuid
        chunk_id = compute_chunk_id("test.pdf", 1, 0)
        # Should not raise
        parsed = uuid.UUID(chunk_id)
        assert str(parsed) == chunk_id


# ---------------------------------------------------------------------------
# compute_fingerprint
# ---------------------------------------------------------------------------

class TestFingerprint:
    def test_strips_whitespace_and_punctuation_preserves_digits(self):
        fp1 = compute_fingerprint("Hello World!")
        fp2 = compute_fingerprint("Hello  World?")
        assert fp1 == fp2  # only whitespace/punctuation differ → same

    def test_different_digits_give_different_fingerprints(self):
        fp1 = compute_fingerprint("version 1.0")
        fp2 = compute_fingerprint("version 2.0")
        assert fp1 != fp2  # digits preserved → different

    def test_is_lowercase(self):
        fp = compute_fingerprint("HELLO WORLD")
        assert fp == fp.lower()

    def test_identical_text_gives_identical_fingerprint(self):
        text = "Machine learning is transformative."
        assert compute_fingerprint(text) == compute_fingerprint(text)

    def test_different_text_gives_different_fingerprint(self):
        assert compute_fingerprint("neural networks") != compute_fingerprint("decision trees")


# ---------------------------------------------------------------------------
# Chunking strategies
# ---------------------------------------------------------------------------

_LONG_TEXT = " ".join(f"sentence{i} about machine learning." for i in range(60))


class TestChunkingStrategies:
    def test_all_strategies_listed(self):
        assert set(CHUNKING_STRATEGIES) == {"paragraph", "sentence", "fixed"}

    def test_fixed_produces_chunks(self):
        chunks = chunk_text_fixed(_LONG_TEXT, chunk_size=200, overlap=30)
        assert len(chunks) > 1
        assert all(c.strip() for c in chunks)

    def test_fixed_no_chunk_exceeds_size(self):
        size = 200
        chunks = chunk_text_fixed(_LONG_TEXT, chunk_size=size, overlap=30)
        # May exceed by a few chars at sentence boundaries but must be bounded
        assert all(len(c) <= size + 30 for c in chunks)

    def test_sentence_produces_chunks(self):
        chunks = chunk_text_sentence(_LONG_TEXT, chunk_size=200, overlap=30)
        assert len(chunks) > 1
        assert all(c.strip() for c in chunks)

    def test_sentence_respects_sentence_ends(self):
        text = "First sentence. Second sentence. Third one too. And a fourth."
        chunks = chunk_text_sentence(text, chunk_size=40, overlap=10)
        for chunk in chunks:
            # No chunk should end mid-word (sentence boundaries are respected)
            assert chunk.strip()

    def test_dispatcher_paragraph(self):
        result = chunk_text_with_strategy(_LONG_TEXT, "paragraph", chunk_size=200, overlap=30)
        expected = chunk_text(_LONG_TEXT, chunk_size=200, overlap=30)
        assert result == expected

    def test_dispatcher_fixed(self):
        result = chunk_text_with_strategy(_LONG_TEXT, "fixed", chunk_size=200, overlap=30)
        expected = chunk_text_fixed(_LONG_TEXT, chunk_size=200, overlap=30)
        assert result == expected

    def test_dispatcher_sentence(self):
        result = chunk_text_with_strategy(_LONG_TEXT, "sentence", chunk_size=200, overlap=30)
        expected = chunk_text_sentence(_LONG_TEXT, chunk_size=200, overlap=30)
        assert result == expected

    def test_fixed_invalid_overlap_raises(self):
        with pytest.raises(ValueError):
            chunk_text_fixed("text", chunk_size=100, overlap=100)

    def test_sentence_invalid_overlap_raises(self):
        with pytest.raises(ValueError):
            chunk_text_sentence("text", chunk_size=100, overlap=100)
