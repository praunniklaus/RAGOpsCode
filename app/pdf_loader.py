"""PDF extraction: yields one PageRecord per non-empty page."""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Iterator

import pdfplumber

from app.config import cfg
from app.models import PageRecord
from app.text_processing import _normalise_pdf_artefacts

logger = logging.getLogger(__name__)


def load_pdfs(data_dir: Path | None = None) -> Iterator[PageRecord]:
    """Yields one PageRecord per non-empty page across all PDFs in data_dir."""
    directory = data_dir or cfg.data_dir
    pdf_files = sorted(directory.glob("*.pdf"))

    if not pdf_files:
        logger.warning("No PDF files found in '%s'", directory)
        return

    for pdf_path in pdf_files:
        logger.info("Loading '%s'", pdf_path.name)
        try:
            yield from extract_pages_from_path(pdf_path)
        except Exception as exc:
            logger.error("Failed to load '%s': %s", pdf_path.name, exc)


def extract_pages_from_path(pdf_path: Path) -> Iterator[PageRecord]:
    """Extract PageRecords from a PDF on disk."""
    with pdfplumber.open(pdf_path) as pdf:
        yield from _extract_pages(pdf, source_name=pdf_path.name)


def extract_pages_from_bytes(pdf_bytes: bytes, source_name: str) -> list[PageRecord]:
    """Extract PageRecords from in-memory PDF bytes."""
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        return list(_extract_pages(pdf, source_name=source_name))


def _extract_pages(pdf: pdfplumber.PDF, source_name: str) -> Iterator[PageRecord]:
    logger.debug("  %d pages in '%s'", len(pdf.pages), source_name)
    for page_index, page in enumerate(pdf.pages):
        raw_text = page.extract_text(
            x_tolerance=3,
            y_tolerance=3,
        ) or ""
        raw_text = _normalise_pdf_artefacts(raw_text)
        if len(raw_text.strip()) < cfg.min_page_chars:
            logger.debug("  Skipping page %d (too short)", page_index + 1)
            continue
        yield PageRecord(
            source=source_name,
            page=page_index + 1,
            text=raw_text,
        )
