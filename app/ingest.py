"""
Ingestion pipeline: PDF → chunks → embeddings → Qdrant.

Usage:
    python -m app.ingest            # ingest all PDFs in data/
    python -m app.ingest --rebuild  # drop collection and rebuild from scratch
    python -m app.ingest --data-dir /path/to/pdfs
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from app.config import cfg
from app.embedding import embed_texts, get_dimension
from app.pdf_loader import load_pdfs
from app.text_processing import CHUNKING_STRATEGIES, process_pages, process_pages_with_strategy
from app.vector_store import ensure_collection, get_client, upsert_chunks

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def run_ingest(
    data_dir: Path | None = None,
    rebuild: bool = False,
    strategy: str = "paragraph",
    collection_name: str | None = None,
    session_id: str | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> dict:
    """Full ingest pipeline: load → chunk → embed → upsert.

    strategy selects the chunking algorithm (paragraph / sentence / fixed).
    collection_name overrides cfg.collection_name — used by chunking_eval to
    build separate per-strategy collections without touching the main one.
    session_id determines which Qdrant instance to use (defaults to active session).
    Returns a summary dict for programmatic callers.
    """
    directory = data_dir or cfg.data_dir
    start = time.perf_counter()

    if not directory.exists():
        logger.error("Data directory '%s' does not exist.", directory)
        sys.exit(1)

    # Health-check Qdrant before doing expensive embedding work
    try:
        get_client(session_id=session_id).get_collections()
    except Exception as exc:
        print(
            f"\n[ERROR] Cannot connect to Qdrant\n"
            f"  Start it with:  docker compose up -d\n"
            f"  Details: {exc}\n",
            file=sys.stderr,
        )
        sys.exit(1)

    # 1. Load pages
    logger.info("=== Step 1/4: Loading PDFs from '%s' ===", directory)
    all_pages = list(load_pdfs(directory))
    if not all_pages:
        logger.error("No content extracted. Aborting.")
        sys.exit(1)

    pdf_names = sorted({p.source for p in all_pages})
    n_pages = len(all_pages)

    # 2. Chunk + clean
    logger.info("=== Step 2/4: Chunking text (strategy=%s) ===", strategy)
    chunks = (
        process_pages(all_pages, chunk_size=chunk_size, overlap=chunk_overlap)
        if strategy == "paragraph"
        else process_pages_with_strategy(
            all_pages,
            strategy=strategy,
            chunk_size=chunk_size,
            overlap=chunk_overlap,
        )
    )

    # 3. Embed
    logger.info("=== Step 3/4: Embedding chunks ===")
    texts = [c.text for c in chunks]
    vectors = embed_texts(texts, show_progress=True)

    # 4. Store in Qdrant
    logger.info("=== Step 4/4: Storing in Qdrant ===")
    col = collection_name or cfg.collection_name
    ensure_collection(vector_dim=get_dimension(), recreate=rebuild, collection_name=col, session_id=session_id)
    upsert_chunks(chunks, vectors, collection_name=col, session_id=session_id)

    elapsed = time.perf_counter() - start

    print("\n" + "=" * 55)
    print("  Ingestion complete")
    print("=" * 55)
    print(f"  PDFs processed  : {len(pdf_names)}")
    for name in pdf_names:
        print(f"    • {name}")
    print(f"  Pages extracted : {n_pages}")
    print(f"  Chunks created  : {len(chunks)}")
    print(f"  Chunking strategy: {strategy}")
    print(f"  Chunk size       : {chunk_size or cfg.chunk_size}")
    print(
        f"  Chunk overlap    : "
        f"{chunk_overlap if chunk_overlap is not None else cfg.chunk_overlap}"
    )
    print(f"  Collection       : {col}")
    print(f"  Chunks upserted  : {len(chunks)}")
    print(f"  Elapsed          : {elapsed:.1f}s")
    print("=" * 55 + "\n")
    return {
        "strategy": strategy,
        "collection": col,
        "pages": n_pages,
        "chunks": len(chunks),
        "pdfs": len(pdf_names),
        "chunk_size": chunk_size or cfg.chunk_size,
        "chunk_overlap": (
            chunk_overlap if chunk_overlap is not None else cfg.chunk_overlap
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest PDFs into Qdrant")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Path to PDF folder (default: data/)",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Drop the existing collection and rebuild from scratch",
    )
    parser.add_argument(
        "--strategy",
        choices=CHUNKING_STRATEGIES,
        default="paragraph",
        help="Chunking strategy (default: paragraph)",
    )
    parser.add_argument(
        "--collection",
        type=str,
        default=None,
        help="Override the target Qdrant collection name",
    )
    args = parser.parse_args()
    run_ingest(
        data_dir=args.data_dir,
        rebuild=args.rebuild,
        strategy=args.strategy,
        collection_name=args.collection,
    )
