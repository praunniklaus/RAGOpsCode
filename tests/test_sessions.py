from __future__ import annotations

import json

import pytest

from app.sessions import SessionConfig, SessionManager


def _write_sessions_file(path, sessions: dict[str, SessionConfig]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump({sid: cfg.to_dict() for sid, cfg in sessions.items()}, f)


@pytest.fixture(autouse=True)
def disable_container_cleanup(monkeypatch):
    monkeypatch.setattr(SessionManager, "cleanup_orphaned_containers", lambda self: None)


def test_rename_session_updates_name_and_persists(tmp_path):
    sessions_file = tmp_path / ".ragops_ui" / "sessions.json"
    _write_sessions_file(
        sessions_file,
        {
            "default": SessionConfig(
                session_id="default",
                name="My Documents",
                qdrant_port=6333,
                qdrant_url="http://localhost:6333",
            ),
            "session_123": SessionConfig(
                session_id="session_123",
                name="Old Name",
                qdrant_port=7000,
                qdrant_url="http://localhost:7000",
            ),
        },
    )

    manager = SessionManager(sessions_file)
    renamed = manager.rename_session("session_123", "New Name")

    assert renamed.name == "New Name"

    reloaded = SessionManager(sessions_file)
    assert reloaded.get_session("session_123").name == "New Name"


def test_rename_session_rejects_duplicate_name(tmp_path):
    sessions_file = tmp_path / ".ragops_ui" / "sessions.json"
    _write_sessions_file(
        sessions_file,
        {
            "default": SessionConfig(
                session_id="default",
                name="My Documents",
                qdrant_port=6333,
                qdrant_url="http://localhost:6333",
            ),
            "session_123": SessionConfig(
                session_id="session_123",
                name="Session A",
                qdrant_port=7000,
                qdrant_url="http://localhost:7000",
            ),
            "session_456": SessionConfig(
                session_id="session_456",
                name="Session B",
                qdrant_port=7001,
                qdrant_url="http://localhost:7001",
            ),
        },
    )

    manager = SessionManager(sessions_file)

    with pytest.raises(ValueError, match="already exists"):
        manager.rename_session("session_123", "Session B")
