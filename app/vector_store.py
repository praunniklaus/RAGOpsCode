"""Qdrant integration: collection management and chunk upsert."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.config import cfg
from app.models import ChunkRecord

logger = logging.getLogger(__name__)

_clients: dict[str, QdrantClient] = {}  # Cache clients per session
_client_urls: dict[str, str] = {}  # Track resolved URL used for each cached client


def get_client(session_id: Optional[str] = None) -> QdrantClient:
    """Returns a cached Qdrant client for the specified session.

    Args:
        session_id: Session identifier (e.g., "default" or "session_xyz").
                   If None, uses the active session from cfg.

    Returns:
        QdrantClient connected to the appropriate Qdrant instance
    """
    global _clients

    if session_id is None:
        session_id = cfg.get_active_session_id()

    url = cfg.get_qdrant_url_for_session(session_id)

    # Return cached client if the session still resolves to the same URL.
    if session_id in _clients and _client_urls.get(session_id) == url:
        return _clients[session_id]

    # Create new client for this session
    logger.info(f"Creating Qdrant client for session '{session_id}' at {url}")
    client = QdrantClient(url=url)
    _clients[session_id] = client
    _client_urls[session_id] = url
    return client


def ensure_collection(
    vector_dim: int,
    recreate: bool = False,
    collection_name: str | None = None,
    session_id: Optional[str] = None,
) -> None:
    """Creates the Qdrant collection if it does not exist.

    Pass recreate=True to drop the existing collection and rebuild from scratch.
    collection_name defaults to cfg.collection_name when not specified.
    session_id determines which Qdrant instance to use (defaults to active session).
    """
    name = collection_name or cfg.collection_name
    client = get_client(session_id=session_id)
    exists = client.collection_exists(name)

    if exists and recreate:
        logger.warning("Deleting existing collection '%s'", name)
        client.delete_collection(name)
        exists = False

    if not exists:
        logger.info(
            "Creating collection '%s' (dim=%d, metric=Cosine)",
            name,
            vector_dim,
        )
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=vector_dim, distance=Distance.COSINE),
        )
    else:
        logger.info(
            "Collection '%s' already exists — skipping creation.", name
        )


def upsert_chunks(
    chunks: List[ChunkRecord],
    vectors: np.ndarray,
    collection_name: str | None = None,
    session_id: Optional[str] = None,
) -> None:
    """Upserts chunk records with their embedding vectors into Qdrant.

    Uses the deterministic ID from ChunkRecord to ensure idempotency: re-ingesting
    the same PDF will overwrite existing points rather than create duplicates.
    Uploads in batches of cfg.upsert_batch_size to stay within payload limits.
    collection_name defaults to cfg.collection_name when not specified.
    session_id determines which Qdrant instance to use (defaults to active session).
    """
    name = collection_name or cfg.collection_name
    client = get_client(session_id=session_id)

    points: List[PointStruct] = [
        PointStruct(
            id=chunk.id,
            vector=vector.tolist(),
            payload={
                "source": chunk.source,
                "page": chunk.page,
                "chunk_index": chunk.chunk_index,
                "text": chunk.text,
                "fingerprint": chunk.fingerprint,
            },
        )
        for chunk, vector in zip(chunks, vectors)
    ]

    for i in range(0, len(points), cfg.upsert_batch_size):
        batch = points[i : i + cfg.upsert_batch_size]
        client.upsert(collection_name=name, points=batch)
        logger.debug("Upserted points %d–%d", i, i + len(batch) - 1)

    logger.info("Stored %d points in '%s'", len(points), name)


# ── Source introspection ──────────────────────────────────────────────────────

@dataclass
class SourceInfo:
    """Aggregate statistics for a single indexed source document."""
    name: str
    chunks: int
    page_min: int
    page_max: int
    page_count: int = field(default=0)


def list_sources(collection_name: str | None = None, session_id: Optional[str] = None) -> list[SourceInfo]:
    """Returns per-document stats for every unique source in the collection.

    Scrolls through all points fetching only ``source`` and ``page`` payload
    fields (no vectors) so the operation is lightweight even for large
    collections.  Results are sorted alphabetically by filename.
    collection_name defaults to cfg.collection_name when not specified.
    session_id determines which Qdrant instance to use (defaults to active session).
    """
    name = collection_name or cfg.collection_name
    client = get_client(session_id=session_id)

    # Return empty list if the collection doesn't exist yet
    if not client.collection_exists(name):
        return []

    # Aggregate: source -> {chunks, pages_set}
    agg: dict[str, dict] = {}
    offset = None

    while True:
        records, next_offset = client.scroll(
            collection_name=name,
            with_payload=["source", "page"],
            with_vectors=False,
            limit=500,
            offset=offset,
        )
        for point in records:
            payload = point.payload or {}
            src = payload.get("source", "unknown")
            page = payload.get("page", 0)
            if src not in agg:
                agg[src] = {"chunks": 0, "pages": set()}
            agg[src]["chunks"] += 1
            agg[src]["pages"].add(page)

        offset = next_offset
        if offset is None:
            break

    result: list[SourceInfo] = []
    for name, data in sorted(agg.items(), key=lambda kv: kv[0].lower()):
        pages = sorted(data["pages"])
        result.append(
            SourceInfo(
                name=name,
                chunks=data["chunks"],
                page_min=pages[0] if pages else 0,
                page_max=pages[-1] if pages else 0,
                page_count=len(pages),
            )
        )
    return result


def get_collection_info(collection_name: str | None = None, session_id: Optional[str] = None) -> dict:
    """Returns basic collection metadata: total points and vector dimension.

    Returns zeros if the collection does not exist yet.
    collection_name defaults to cfg.collection_name when not specified.
    session_id determines which Qdrant instance to use (defaults to active session).
    """
    name = collection_name or cfg.collection_name
    client = get_client(session_id=session_id)
    if not client.collection_exists(name):
        return {"total_points": 0, "vector_dim": 0}
    info = client.get_collection(name)
    return {
        "total_points": info.points_count,
        "vector_dim": info.config.params.vectors.size,
    }
