"""Local SentenceTransformer embedding with a lazy-loaded singleton."""

from __future__ import annotations

import logging
import threading
import traceback
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import cfg

logger = logging.getLogger(__name__)

_model: SentenceTransformer | None = None
# Lock prevents two threads both seeing _model is None and loading in parallel.
_model_lock = threading.Lock()


def get_model() -> SentenceTransformer:
    """Lazy-loads and caches the embedding model (thread-safe singleton).

    Uses double-checked locking so the fast path (model already loaded) never
    acquires the lock, while concurrent first-calls still serialise correctly.
    """
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:   # re-check after acquiring lock
                logger.info("Loading embedding model '%s' ...", cfg.embedding_model)
                # Debug: log the call-stack so double-loads are immediately traceable.
                logger.debug(
                    "Model load triggered from:\n%s",
                    "".join(traceback.format_stack()[:-1]),
                )
                _model = SentenceTransformer(cfg.embedding_model)
                # Validate actual output dimension matches config.
                _check_vec = _model.encode(["dim-check"], normalize_embeddings=False)
                actual_dim = int(_check_vec.shape[1])
                if actual_dim != cfg.embedding_dim:
                    raise RuntimeError(
                        f"Embedding dimension mismatch: '{cfg.embedding_model}' outputs "
                        f"{actual_dim}-dim vectors but cfg.embedding_dim={cfg.embedding_dim}. "
                        f"Update EMBEDDING_DIM in .env to {actual_dim} and re-run ingest."
                    )
                logger.info("Model loaded. Vector dimension: %d", get_dimension())
    return _model


def get_dimension() -> int:
    """Returns the embedding vector dimension for the configured model.

    Calls ``get_embedding_dimension()`` (sentence-transformers ≥ 3.x) and
    falls back to the deprecated ``get_sentence_embedding_dimension()`` for
    older installs.  Using try/except rather than hasattr avoids the
    FutureWarning that the old method emits when it detects a new runtime.
    """
    model = get_model()
    try:
        return int(model.get_embedding_dimension())        # ≥ 3.x
    except AttributeError:
        return int(model.get_sentence_embedding_dimension())  # < 3.x


def embed_texts(texts: List[str], show_progress: bool = False) -> np.ndarray:
    """
    Embeds a list of texts in batches.
    Returns L2-normalised float32 ndarray of shape (N, dim).
    L2 normalisation means cosine similarity == dot product, which Qdrant exploits.
    """
    model = get_model()
    logger.debug(
        "Embedding %d texts (batch_size=%d) ...", len(texts), cfg.embedding_batch_size
    )
    vectors = model.encode(
        texts,
        batch_size=cfg.embedding_batch_size,
        normalize_embeddings=True,
        show_progress_bar=show_progress,
        convert_to_numpy=True,
    )
    return vectors.astype(np.float32)


def embed_query(query: str) -> np.ndarray:
    """Embeds a single query string; returns a 1-D float32 array."""
    # BGE models use a retrieval prefix for better asymmetric search quality.
    if "bge" in cfg.embedding_model.lower():
        query = f"Represent this sentence for searching relevant passages: {query}"
    return embed_texts([query])[0]
