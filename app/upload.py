"""
Ingest uploaded PDF bytes into a named Qdrant collection.

Reuses the full pipeline (pdf_loader → text_processing → embedding → vector_store)
so uploaded documents are chunked and embedded identically to the indexed corpus.
Re-uploading the same file is idempotent — deterministic UUID5 chunk IDs mean
existing points are overwritten, not duplicated.
"""

from __future__ import annotations

import logging
from pathlib import Path

from app.config import cfg
from app.embedding import embed_texts, get_dimension
from app.pdf_loader import extract_pages_from_bytes
from app.text_processing import process_pages
from app.vector_store import ensure_collection, upsert_chunks

logger = logging.getLogger(__name__)

# Resolve data_dir from project root regardless of launch CWD
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DATA_DIR = cfg.data_dir if cfg.data_dir.is_absolute() else _PROJECT_ROOT / cfg.data_dir


def ingest_upload(
    pdf_bytes: bytes,
    filename: str,
    collection_name: str,
    session_id: str | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> dict[str, int]:
    """Process a PDF from raw bytes and upsert into the given Qdrant collection.

    Args:
        pdf_bytes:       Raw PDF file content.
        filename:        Original filename — used as the ``source`` field in every
                         chunk so citations show the right document name.
        collection_name: Target Qdrant collection.  The collection is created
                         automatically if it does not exist.
        session_id:      Target Qdrant instance (defaults to active session).

    Returns:
        Summary dict with keys ``pages``, ``chunks``, ``skipped``.
    """
    # ── 1. Extract pages ──────────────────────────────────────────────────────
    try:
        pages = extract_pages_from_bytes(pdf_bytes, source_name=filename)
    except Exception as exc:
        raise ValueError(f"Cannot read PDF '{filename}': {exc}") from exc

    n_pages = len(pages)
    if not pages:
        logger.warning("No extractable text in '%s' (all pages too short or image-only)", filename)
        return {"pages": 0, "chunks": 0, "skipped": 0}

    # ── 2. Chunk + clean ──────────────────────────────────────────────────────
    chunks = process_pages(pages, chunk_size=chunk_size, overlap=chunk_overlap)

    if not chunks:
        return {"pages": n_pages, "chunks": 0, "skipped": n_pages}

    # ── 3. Embed ──────────────────────────────────────────────────────────────
    texts = [c.text for c in chunks]
    vectors = embed_texts(texts)

    # ── 4. Store ──────────────────────────────────────────────────────────────
    # Never recreate the collection — accumulated uploads must persist across calls.
    ensure_collection(vector_dim=get_dimension(), collection_name=collection_name, session_id=session_id)
    upsert_chunks(chunks, vectors, collection_name=collection_name, session_id=session_id)

    # ── 5. Persist PDF bytes so the viewer can open the source file ───────────
    if session_id and session_id != "default":
        uploads_dir = _DATA_DIR / "uploads" / session_id
    else:
        uploads_dir = _DATA_DIR / "uploads"
    try:
        uploads_dir.mkdir(parents=True, exist_ok=True)
        (uploads_dir / filename).write_bytes(pdf_bytes)
        logger.debug("Saved PDF copy to '%s'", uploads_dir / filename)
    except Exception as exc:
        # Non-fatal — chunks are already in Qdrant; viewer just won't be available
        logger.warning("Could not save PDF copy for '%s': %s", filename, exc)

    logger.info(
        "Ingested '%s' → %d chunks into collection '%s'",
        filename, len(chunks), collection_name,
    )
    return {
        "pages": n_pages,
        "chunks": len(chunks),
        "skipped": 0,
        "chunk_size": chunk_size or cfg.chunk_size,
        "chunk_overlap": chunk_overlap if chunk_overlap is not None else cfg.chunk_overlap,
    }


def delete_source(filename: str, collection_name: str, session_id: str | None = None) -> int:
    """Removes all chunks for a given source filename from the collection.

    Returns the number of points deleted.
    """
    from qdrant_client.models import Filter, FieldCondition, MatchValue
    from app.vector_store import get_client

    client = get_client(session_id=session_id)
    result = client.delete(
        collection_name=collection_name,
        points_selector=Filter(
            must=[FieldCondition(key="source", match=MatchValue(value=filename))]
        ),
    )
    deleted = getattr(result, "deleted", 0) or 0
    logger.info("Deleted %d points for source '%s'", deleted, filename)
    return deleted
