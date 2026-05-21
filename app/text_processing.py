"""Text cleaning and chunking for ingested PDF pages."""

from __future__ import annotations

import re
import logging
from typing import List

from app.config import cfg
from app.models import ChunkRecord, PageRecord, compute_chunk_id, compute_fingerprint

logger = logging.getLogger(__name__)

CHUNKING_STRATEGIES = ["paragraph", "sentence", "fixed"]


def _normalise_pdf_artefacts(text: str) -> str:
    """Repairs common PDF extraction artefacts before chunking."""
    ligatures = {
        "ﬀ": "ff",
        "ﬁ": "fi",
        "ﬂ": "fl",
        "ﬃ": "ffi",
        "ﬄ": "ffl",
    }
    for bad, good in ligatures.items():
        text = text.replace(bad, good)

    # Some PDFs split the first letter from the rest of a capitalised word:
    # "W alter", "F reud", "V om". Keep the heuristic narrow to avoid
    # collapsing ordinary phrases like "A lot".
    text = re.sub(r"\b([B-HJ-Z])\s+([a-z][a-z]+)\b", r"\1\2", text)
    return text


def clean_text(text: str) -> str:
    """Normalises whitespace and joins hyphenated line breaks."""
    text = _normalise_pdf_artefacts(text)
    # Re-join hyphenated line breaks (e.g. 'infor-\nmation' → 'information')
    text = re.sub(r"-\n", "", text)
    # Collapse multiple blank lines into one paragraph break first (protect them)
    text = re.sub(r"\n{2,}", "\n\n", text)
    # Replace single mid-sentence newlines with a space.
    # (?<!\n) ensures we don't touch the second \n of a \n\n paragraph break.
    text = re.sub(r"(?<!\n)(?<![.!?])\n(?!\n)", " ", text)
    # Collapse horizontal whitespace
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def chunk_text(
    text: str,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> List[str]:
    """Paragraph-aware chunker with character-level fallback.

    Strategy:
    1. Split the cleaned text on double-newlines (paragraph/slide-bullet boundaries).
    2. Accumulate whole paragraphs into a bucket until the next paragraph would
       exceed *chunk_size*.  Flush the bucket as a chunk, then start a new one —
       carrying over the last paragraph as overlap context if it fits within the
       *overlap* window.
    3. Single paragraphs that are themselves longer than *chunk_size* are handled
       by the character-level fallback ``_char_split``, which respects sentence
       boundaries.

    This avoids the main weakness of a pure sliding-window approach: mid-sentence
    cuts and title-only pages inflating retrieval results.
    """
    size = chunk_size or cfg.chunk_size
    ovlp = overlap if overlap is not None else cfg.chunk_overlap

    if ovlp >= size:
        raise ValueError("overlap must be smaller than chunk_size")

    # Split into paragraphs; discard blanks
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    if not paragraphs:
        return []

    chunks: List[str] = []
    bucket: List[str] = []
    bucket_len: int = 0

    def _flush() -> None:
        joined = "\n\n".join(bucket).strip()
        if joined:
            chunks.append(joined)

    for para in paragraphs:
        para_len = len(para)

        # Paragraph is too long for a single chunk — sub-split it
        if para_len > size:
            if bucket:
                _flush()
                bucket, bucket_len = [], 0
            chunks.extend(_char_split(para, size, ovlp))
            continue

        sep = 2 if bucket else 0  # "\n\n" separator cost
        if bucket and bucket_len + sep + para_len > size:
            _flush()
            # Carry-over overlap: repeat last paragraph if it fits in the window
            if bucket and len(bucket[-1]) <= ovlp:
                prev = bucket[-1]
                bucket = [prev, para]
                bucket_len = len(prev) + 2 + para_len
            else:
                bucket = [para]
                bucket_len = para_len
        else:
            bucket.append(para)
            bucket_len += sep + para_len

    if bucket:
        _flush()

    return chunks


def _char_split(text: str, size: int, overlap: int) -> List[str]:
    """Character-level sliding-window split for single overlong paragraphs."""
    step = max(1, size - overlap)
    chunks: List[str] = []
    start = 0
    while start < len(text):
        segment = text[start : start + size]
        if start + size < len(text):
            boundary = _last_sentence_boundary(segment)
            if boundary:
                segment = segment[:boundary].rstrip()
        stripped = segment.strip()
        if stripped:
            chunks.append(stripped)
        start += step
    return chunks


def _last_sentence_boundary(text: str) -> int | None:
    """Returns the index just after the last '.', '!', or '?' in text, or None."""
    matches = list(re.finditer(r"[.!?][\s]", text))
    if matches:
        return matches[-1].end()
    return None


def chunk_text_fixed(
    text: str,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> List[str]:
    """Naive fixed-size character sliding window — no semantic awareness.

    Baseline strategy that ignores paragraph and sentence structure.
    Included as a controlled comparison to show why semantic chunking matters.
    """
    size = chunk_size or cfg.chunk_size
    ovlp = overlap if overlap is not None else cfg.chunk_overlap
    if ovlp >= size:
        raise ValueError("overlap must be smaller than chunk_size")
    return _char_split(text, size, ovlp)


def _split_sentences(text: str) -> List[str]:
    """Split text into individual sentences using punctuation boundaries."""
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def chunk_text_sentence(
    text: str,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> List[str]:
    """Sentence-boundary chunker: accumulate sentences up to chunk_size, then flush.

    Respects sentence boundaries so chunks never cut mid-sentence, but lacks
    paragraph-level semantic grouping (related bullet points may split across
    chunks). Falls back to _char_split for sentences longer than chunk_size.
    """
    size = chunk_size or cfg.chunk_size
    ovlp = overlap if overlap is not None else cfg.chunk_overlap
    if ovlp >= size:
        raise ValueError("overlap must be smaller than chunk_size")

    sentences = _split_sentences(text)
    if not sentences:
        return []

    chunks: List[str] = []
    bucket: List[str] = []
    bucket_len = 0

    for sent in sentences:
        sent_len = len(sent)
        sep = 1 if bucket else 0  # space between sentences

        if sent_len > size:
            if bucket:
                chunks.append(" ".join(bucket))
                bucket, bucket_len = [], 0
            chunks.extend(_char_split(sent, size, ovlp))
            continue

        if bucket and bucket_len + sep + sent_len > size:
            chunks.append(" ".join(bucket))
            # Carry-over overlap: repeat last sentences fitting within ovlp window
            overlap_bucket: List[str] = []
            overlap_len = 0
            for s in reversed(bucket):
                extra = (1 if overlap_bucket else 0) + len(s)
                if overlap_len + extra <= ovlp:
                    overlap_bucket.insert(0, s)
                    overlap_len += extra
                else:
                    break
            bucket = overlap_bucket + [sent]
            bucket_len = overlap_len + (1 if overlap_bucket else 0) + sent_len
        else:
            bucket.append(sent)
            bucket_len += sep + sent_len

    if bucket:
        chunks.append(" ".join(bucket))

    return chunks


def chunk_text_with_strategy(
    text: str,
    strategy: str,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> List[str]:
    """Dispatch to the named chunking strategy.

    strategy must be one of CHUNKING_STRATEGIES:
      'paragraph'  — paragraph-aware accumulation (default, best for dense document prose)
      'sentence'   — sentence-boundary accumulation
      'fixed'      — naive character sliding window (baseline)
    """
    if strategy == "fixed":
        return chunk_text_fixed(text, chunk_size, overlap)
    if strategy == "sentence":
        return chunk_text_sentence(text, chunk_size, overlap)
    return chunk_text(text, chunk_size, overlap)  # "paragraph" / default


def process_pages_with_strategy(
    pages: List[PageRecord],
    strategy: str = "paragraph",
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> List[ChunkRecord]:
    """Like process_pages but uses a named chunking strategy.

    Keeps all other parameters constant so only the chunking logic varies —
    the design constraint for a fair comparison between strategies.
    """
    all_chunks: List[ChunkRecord] = []
    skipped = 0

    for page in pages:
        cleaned = clean_text(page.text)
        raw_chunks = chunk_text_with_strategy(
            cleaned,
            strategy,
            chunk_size=chunk_size,
            overlap=overlap,
        )

        chunk_index = 0
        for text in raw_chunks:
            if len(text) < cfg.min_chunk_chars:
                skipped += 1
                continue
            all_chunks.append(
                ChunkRecord(
                    id=compute_chunk_id(page.source, page.page, chunk_index),
                    source=page.source,
                    page=page.page,
                    chunk_index=chunk_index,
                    text=text,
                    fingerprint=compute_fingerprint(text),
                )
            )
            chunk_index += 1

    logger.info(
        "Strategy '%s': created %d chunks from %d pages (%d short dropped)",
        strategy,
        len(all_chunks),
        len(pages),
        skipped,
    )
    return all_chunks


def process_pages(
    pages: List[PageRecord],
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> List[ChunkRecord]:
    """Cleans, chunks, and annotates pages — returns a flat list of ChunkRecords.

    Drops chunks shorter than ``cfg.min_chunk_chars`` (default 80 chars) to
    avoid indexing cover-page fragments and near-empty PDF artefacts.
    """
    all_chunks: List[ChunkRecord] = []
    skipped = 0

    for page in pages:
        cleaned = clean_text(page.text)
        raw_chunks = chunk_text(cleaned, chunk_size=chunk_size, overlap=overlap)

        chunk_index = 0
        for text in raw_chunks:
            if len(text) < cfg.min_chunk_chars:
                logger.debug(
                    "Dropping short chunk (len=%d, page=%d, src=%s): '%.50s'",
                    len(text),
                    page.page,
                    page.source,
                    text,
                )
                skipped += 1
                continue

            all_chunks.append(
                ChunkRecord(
                    id=compute_chunk_id(page.source, page.page, chunk_index),
                    source=page.source,
                    page=page.page,
                    chunk_index=chunk_index,
                    text=text,
                    fingerprint=compute_fingerprint(text),
                )
            )
            chunk_index += 1

    logger.info(
        "Created %d chunks from %d pages (%d short chunks dropped)",
        len(all_chunks),
        len(pages),
        skipped,
    )
    return all_chunks
