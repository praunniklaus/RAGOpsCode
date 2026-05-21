"""
Conservative query normalization for regulatory documents.

Expands common legal-reference abbreviations without inventing new section paths.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class QueryNormalization:
    """Result of query normalization."""

    original_query: str
    normalized_query: str
    expanded_sections: dict[str, str]


_REFERENCE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bArt\.\s*(\d+(?:\.\d+)*)", re.IGNORECASE), "Article {value}"),
    (re.compile(r"\bSec\.\s*(\d+(?:\.\d+)*)", re.IGNORECASE), "Section {value}"),
    (re.compile(r"\bCl\.\s*(\d+(?:\.\d+)*)", re.IGNORECASE), "Clause {value}"),
    (re.compile(r"\bPara\.\s*(\d+(?:\.\d+)*)", re.IGNORECASE), "Paragraph {value}"),
    (re.compile(r"§\s*(\d+[a-zA-Z]?(?:\.\d+)*)"), "Section {value}"),
)


def normalize_query(query: str) -> QueryNormalization:
    """Normalize common legal-reference abbreviations.

    The normalization is intentionally conservative:
    - expands explicit abbreviations like "Art. 22" -> "Article 22"
    - preserves the original reference in metadata
    - does not rewrite bare numeric references like "4.01"
    """

    normalized = query
    expanded_sections: dict[str, str] = {}

    for pattern, template in _REFERENCE_PATTERNS:
        def replace(match: re.Match[str]) -> str:
            original = match.group(0)
            value = match.group(1)
            replacement = template.format(value=value)
            expanded_sections[original] = replacement
            return replacement

        normalized = pattern.sub(replace, normalized)

    return QueryNormalization(
        original_query=query,
        normalized_query=normalized,
        expanded_sections=expanded_sections,
    )
