"""
Central configuration for the RAG pipeline.

All settings can be overridden via environment variables or a .env file.
Naming convention: the env var for field `foo_bar` is `FOO_BAR`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Paths
    data_dir: Path = Path("data")

    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    collection_name: str = "regulatory_documents"
    user_collection_name: str = "user_uploads"

    # Embedding
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    embedding_batch_size: int = 64

    # Chunking
    chunk_size: int = 800
    chunk_overlap: int = 150
    min_page_chars: int = 100   # pages shorter than this are skipped (filters cover pages / artefacts)
    min_chunk_chars: int = 80   # chunks shorter than this are dropped after splitting
    upsert_batch_size: int = 256

    # Search
    # Search defaults should be revalidated per document corpus.
    # These values remain conservative starting points until a regulatory-domain
    # eval set and parameter sweep calibrate these for the regulatory document corpus.
    default_top_k: int = 10
    max_top_k: int = 20
    score_threshold: float = 0.30

    # LLM
    llm_provider: str = "anthropic"
    llm_model: str = "claude-sonnet-4-6"
    max_context_chars: int = 8000
    temperature: float = 0.0

    # API keys (read from env — never hardcode)
    anthropic_api_key: str = Field(default="")
    openai_api_key: str = Field(default="")
    gemini_api_key: str = Field(default="")

    # Session management (runtime, not persisted to .env)
    _active_session_id: str = "default"  # Runtime session ID

    def set_active_session(self, session_id: str) -> None:
        """Set the currently active session.

        Args:
            session_id: Session identifier (e.g., "default" or "session_xyz")
        """
        self._active_session_id = session_id

    def get_active_session_id(self) -> str:
        """Get the currently active session ID.

        Returns:
            Session identifier
        """
        return self._active_session_id

    def get_qdrant_url_for_session(self, session_id: Optional[str] = None) -> str:
        """Get Qdrant URL for a specific session.

        Args:
            session_id: Session identifier. If None, uses active session.
                       If "default", always uses main Qdrant URL.

        Returns:
            Qdrant URL (e.g., "http://localhost:6333" or "http://localhost:6334")
        """
        if session_id is None:
            session_id = self._active_session_id

        # Default session always uses main Qdrant
        if session_id == "default":
            return self.qdrant_url

        # For user sessions, always reload SessionManager from disk so sessions
        # created during the current app runtime resolve to the correct Qdrant.
        try:
            # Lazy import to avoid circular imports
            from app.sessions import SessionManager

            sessions_file = Path(".ragops_ui") / "sessions.json"
            session = SessionManager(sessions_file).get_session(session_id)
            if session:
                return session.qdrant_url
            else:
                # Fallback to default if session not found
                return self.qdrant_url
        except Exception:
            # If anything fails, fallback to default
            return self.qdrant_url


# Singleton used across modules
cfg = Settings()
