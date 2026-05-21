"""Tests for conservative regulatory query normalization."""

from app.query_normalizer import normalize_query


class TestNormalizeQuery:
    def test_leaves_explicit_section_reference_unchanged(self):
        result = normalize_query("What about section 4.02?")
        assert result.normalized_query == result.original_query
        assert result.expanded_sections == {}

    def test_does_not_invent_bare_numeric_section_paths(self):
        result = normalize_query("Is 4.01 compliant?")
        assert result.normalized_query == result.original_query
        assert result.expanded_sections == {}

    def test_does_not_expand_decimal_numbers(self):
        result = normalize_query("A value of 50.5 is mentioned")
        assert result.normalized_query == result.original_query
        assert result.expanded_sections == {}

    def test_expands_article_abbreviation(self):
        result = normalize_query("Was sagt Art. 22 dazu?")
        assert result.normalized_query == "Was sagt Article 22 dazu?"
        assert result.expanded_sections["Art. 22"] == "Article 22"

    def test_expands_article_abbreviation_without_space(self):
        result = normalize_query("Art.22 ist relevant")
        assert result.normalized_query == "Article 22 ist relevant"
        assert result.expanded_sections["Art.22"] == "Article 22"

    def test_expands_multiple_reference_types(self):
        result = normalize_query("Compare Sec. 4.2 with Cl. 7 and § 12")
        assert "Section 4.2" in result.normalized_query
        assert "Clause 7" in result.normalized_query
        assert "Section 12" in result.normalized_query
        assert len(result.expanded_sections) == 3

    def test_no_expansion_without_references(self):
        result = normalize_query("Summarize the retention obligations.")
        assert result.normalized_query == result.original_query
        assert result.expanded_sections == {}
