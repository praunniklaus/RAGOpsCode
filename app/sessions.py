"""
Session Management for InsightPDF.

Handles creation, deletion, and lifecycle of isolated document sessions.
Each session runs its own Qdrant instance for complete data isolation.
"""

from __future__ import annotations

import json
import logging
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from uuid import uuid4

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

# Also add file logging for debugging Streamlit issues
_log_file = Path(__file__).parent.parent / ".ragops_ui" / "session_creation.log"
try:
    _log_file.parent.mkdir(parents=True, exist_ok=True)
    _file_handler = logging.FileHandler(_log_file)
    _file_handler.setLevel(logging.DEBUG)
    _file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(_file_handler)
except Exception:
    pass  # If file logging fails, continue anyway


@dataclass
class SessionConfig:
    """Metadata for a single session."""

    session_id: str
    name: str
    qdrant_port: int
    qdrant_url: str
    collection_name: str = "user_uploads"
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    docker_container_id: str = ""

    def to_dict(self) -> dict:
        """Convert to dict for JSON serialization."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> SessionConfig:
        """Create from dict."""
        return cls(**data)


class SessionManager:
    """Manages multi-session lifecycle: creation, deletion, Qdrant orchestration."""

    def __init__(self, sessions_file: Path):
        """Initialize session manager.

        Args:
            sessions_file: Path to sessions.json metadata file
        """
        self.sessions_file = sessions_file
        self._sessions: dict[str, SessionConfig] = {}
        self._qdrant_container_prefix = "qdrant-session"
        self._base_qdrant_port = 6333
        self._min_user_port = 7000  # Start user sessions at higher port to avoid conflicts
        self._load_sessions()

    def _load_sessions(self) -> None:
        """Load sessions from disk, creating default if needed."""
        if self.sessions_file.exists():
            try:
                with open(self.sessions_file) as f:
                    data = json.load(f)
                self._sessions = {
                    sid: SessionConfig.from_dict(cfg) for sid, cfg in data.items()
                }
                logger.info(f"Loaded {len(self._sessions)} sessions from {self.sessions_file}")
            except Exception as e:
                logger.error(f"Failed to load sessions: {e}. Creating defaults.")
                self._sessions = {}
        else:
            self.sessions_file.parent.mkdir(parents=True, exist_ok=True)

        # Ensure default session exists
        if "default" not in self._sessions:
            self._sessions["default"] = SessionConfig(
                session_id="default",
                name="My Documents",
                qdrant_port=self._base_qdrant_port,
                qdrant_url="http://localhost:6333",
                docker_container_id="",  # Default uses main docker-compose instance
            )
            self._save_sessions()

        # Clean up orphaned containers on startup
        self.cleanup_orphaned_containers()

    def _save_sessions(self) -> None:
        """Persist sessions to disk."""
        try:
            self.sessions_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.sessions_file, "w") as f:
                data = {sid: cfg.to_dict() for sid, cfg in self._sessions.items()}
                json.dump(data, f, indent=2)
            logger.debug(f"Saved {len(self._sessions)} sessions to {self.sessions_file}")
        except Exception as e:
            logger.error(f"Failed to save sessions: {e}")

    def _get_available_port(self) -> int:
        """Find next available port starting from base_qdrant_port + 1.

        Checks session metadata, Docker containers, and OS-level port bindings.
        Returns:
            Available port number
        """
        import socket

        # Ports in our session metadata
        used_ports = {cfg.qdrant_port for cfg in self._sessions.values()}

        # Also check actual Docker containers to handle orphaned ones
        try:
            result = subprocess.run(
                ["docker", "ps", "-a", "--no-trunc", "--filter", f"name={self._qdrant_container_prefix}"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode == 0:
                for line in result.stdout.split("\n")[1:]:  # Skip header
                    if not line.strip():
                        continue
                    # Extract port from "0.0.0.0:6334->6333/tcp" format
                    if "->" in line:
                        parts = line.split()
                        for part in parts:
                            if "->" in part and ":" in part:
                                port_str = part.split(":")[1].split("->")[0]
                                try:
                                    used_ports.add(int(port_str))
                                except (ValueError, IndexError):
                                    pass
        except Exception:
            pass

        # Find first available port, starting from min_user_port to avoid Docker conflicts
        port = self._min_user_port
        max_attempts = 100
        attempts = 0

        while attempts < max_attempts:
            if port not in used_ports:
                # Check if port is actually available at OS level
                try:
                    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    sock.settimeout(0.5)
                    result = sock.connect_ex(("127.0.0.1", port))
                    sock.close()
                    if result != 0:  # Connection failed = port is free
                        return port
                except Exception:
                    return port  # If check fails, assume port is free

            port += 1
            attempts += 1

        raise RuntimeError(f"Could not find available port after {max_attempts} attempts starting from {self._min_user_port}")

    def _start_qdrant_container(self, session_id: str, port: int) -> str:
        """Start Qdrant Docker container for this session.

        Args:
            session_id: Session identifier
            port: Port to expose Qdrant on

        Returns:
            Docker container ID

        Raises:
            RuntimeError: If container fails to start
        """
        container_name = f"{self._qdrant_container_prefix}-{session_id}"

        try:
            import time
            # Start container in detached mode
            logger.info(f"Starting Docker container on port {port}...")
            result = subprocess.run(
                [
                    "docker",
                    "run",
                    "--detach",
                    f"--name={container_name}",
                    f"-p={port}:6333",
                    "qdrant/qdrant",
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )

            # Log both stdout and stderr for debugging
            logger.debug(f"Docker run returncode: {result.returncode}")
            if result.stdout:
                logger.debug(f"Docker stdout: {result.stdout.strip()}")
            if result.stderr:
                logger.debug(f"Docker stderr: {result.stderr.strip()}")

            if result.returncode != 0:
                error_msg = result.stderr.strip() if result.stderr else "Unknown error"
                raise RuntimeError(f"Docker failed with code {result.returncode}: {error_msg}")

            container_id = result.stdout.strip()
            if not container_id:
                raise RuntimeError("Docker run succeeded but returned no container ID")

            logger.info(f"Started Qdrant container {container_id} on port {port}")

            # Wait briefly for container to start
            time.sleep(2)

            # Verify container is actually running
            check_result = subprocess.run(
                ["docker", "ps", "--filter", f"id={container_id}", "--quiet"],
                capture_output=True,
                text=True,
                timeout=5,
            )

            if not check_result.stdout.strip():
                # Container didn't start, check if it exists but is stopped
                check_all = subprocess.run(
                    ["docker", "ps", "-a", "--filter", f"id={container_id}", "--quiet"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if check_all.stdout.strip():
                    raise RuntimeError(f"Container {container_id} exists but is not running. Check docker logs.")
                else:
                    raise RuntimeError(f"Container {container_id} was not created successfully")

            logger.info(f"Verified container {container_id} is running on port {port}")
            return container_id

        except FileNotFoundError:
            raise RuntimeError(
                "Docker not found. Please ensure Docker is installed and running."
            )
        except subprocess.TimeoutExpired as e:
            raise RuntimeError(f"Docker command timed out: {e}")

    def create_session(self, name: str) -> SessionConfig:
        """Create a new document session.

        Args:
            name: User-friendly session name

        Returns:
            SessionConfig for the new session

        Raises:
            ValueError: If name is invalid or already exists
            RuntimeError: If Docker fails
        """
        # Validate name
        if not name or not name.strip():
            raise ValueError("Session name cannot be empty")
        if len(name) > 100:
            raise ValueError("Session name too long (max 100 chars)")
        if any(cfg.name == name for cfg in self._sessions.values()):
            raise ValueError(f"Session name '{name}' already exists")

        # Try to create with port allocation (with retries for port conflicts)
        max_attempts = 3
        last_error = None

        for attempt in range(max_attempts):
            try:
                # Generate session ID and allocate port
                session_id = f"session_{uuid4().hex[:12]}"
                port = self._get_available_port()

                # Start Qdrant container
                container_id = self._start_qdrant_container(session_id, port)

                # Create session config
                session = SessionConfig(
                    session_id=session_id,
                    name=name.strip(),
                    qdrant_port=port,
                    qdrant_url=f"http://localhost:{port}",
                    docker_container_id=container_id,
                )

                # Save and return
                self._sessions[session_id] = session
                self._save_sessions()
                logger.info(f"Created session '{name}' (ID: {session_id})")
                return session

            except RuntimeError as e:
                last_error = e
                if attempt < max_attempts - 1:
                    logger.warning(f"Port allocation attempt {attempt + 1} failed: {e}. Retrying...")
                    # Wait a bit before retrying
                    import time
                    time.sleep(1)
                continue

        raise RuntimeError(f"Failed to create session after {max_attempts} attempts: {last_error}")

    def delete_session(self, session_id: str) -> None:
        """Delete a session and stop its Qdrant container.

        Args:
            session_id: Session to delete

        Raises:
            ValueError: If session doesn't exist or is the default session
        """
        if session_id not in self._sessions:
            raise ValueError(f"Session '{session_id}' not found")
        if session_id == "default":
            raise ValueError("Cannot delete the default session")

        session = self._sessions[session_id]
        container_name = f"{self._qdrant_container_prefix}-{session_id}"

        # Stop and remove Docker container
        if session.docker_container_id:
            try:
                subprocess.run(
                    ["docker", "stop", container_name],
                    capture_output=True,
                    timeout=10,
                )
                subprocess.run(
                    ["docker", "rm", container_name],
                    capture_output=True,
                    timeout=10,
                )
                logger.info(f"Stopped Qdrant container for session {session_id}")
            except Exception as e:
                logger.warning(f"Failed to stop Qdrant container: {e}")

        # Remove session metadata
        del self._sessions[session_id]
        self._save_sessions()

        # Remove session upload directory if it exists
        from app.config import cfg

        upload_dir = cfg.data_dir / "uploads" / session_id
        if upload_dir.exists():
            import shutil

            try:
                shutil.rmtree(upload_dir)
                logger.info(f"Removed upload directory for session {session_id}")
            except Exception as e:
                logger.warning(f"Failed to remove upload directory: {e}")

        logger.info(f"Deleted session '{session_id}'")

    def rename_session(self, session_id: str, new_name: str) -> SessionConfig:
        """Rename an existing session.

        Args:
            session_id: Session identifier
            new_name: New user-facing name

        Returns:
            Updated SessionConfig

        Raises:
            ValueError: If the session doesn't exist or the new name is invalid
        """
        session = self._sessions.get(session_id)
        if session is None:
            raise ValueError(f"Session '{session_id}' not found")

        cleaned_name = new_name.strip()
        if not cleaned_name:
            raise ValueError("Session name cannot be empty")
        if len(cleaned_name) > 100:
            raise ValueError("Session name too long (max 100 chars)")
        if any(
            cfg.name == cleaned_name and cfg.session_id != session_id
            for cfg in self._sessions.values()
        ):
            raise ValueError(f"Session name '{cleaned_name}' already exists")

        session.name = cleaned_name
        self._save_sessions()
        logger.info(f"Renamed session '{session_id}' to '{cleaned_name}'")
        return session

    def get_session(self, session_id: str) -> Optional[SessionConfig]:
        """Get session config by ID.

        Args:
            session_id: Session identifier

        Returns:
            SessionConfig or None if not found
        """
        return self._sessions.get(session_id)

    def list_sessions(self) -> list[SessionConfig]:
        """Get all sessions.

        Returns:
            List of SessionConfig, with default session first
        """
        default = self._sessions.get("default")
        others = [cfg for sid, cfg in self._sessions.items() if sid != "default"]
        result = []
        if default:
            result.append(default)
        result.extend(sorted(others, key=lambda x: x.created_at))
        return result

    def cleanup_orphaned_containers(self) -> None:
        """Stop any Qdrant containers without matching session metadata.

        Useful on app startup to clean up crashed containers.
        """
        active_containers = {cfg.docker_container_id for cfg in self._sessions.values()}

        try:
            result = subprocess.run(
                ["docker", "ps", "-a", "--no-trunc", "--filter", f"name={self._qdrant_container_prefix}"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if result.returncode != 0:
                logger.warning("Failed to list Docker containers")
                return

            # Parse container list and remove orphaned ones
            for line in result.stdout.split("\n")[1:]:  # Skip header
                if not line.strip():
                    continue
                parts = line.split()
                container_id = parts[0] if parts else ""
                if container_id and container_id not in active_containers:
                    try:
                        subprocess.run(
                            ["docker", "rm", "-f", container_id],
                            capture_output=True,
                            timeout=10,
                        )
                        logger.info(f"Cleaned up orphaned container {container_id}")
                    except Exception as e:
                        logger.warning(f"Failed to clean up container: {e}")

        except Exception as e:
            logger.warning(f"Failed to cleanup orphaned containers: {e}")

    def validate_session_qdrant(self, session_id: str) -> bool:
        """Check if a session's Qdrant is reachable.

        Args:
            session_id: Session to validate

        Returns:
            True if Qdrant is responding
        """
        session = self.get_session(session_id)
        if not session:
            return False

        try:
            import httpx

            response = httpx.get(f"{session.qdrant_url}/health", timeout=2)
            return response.status_code == 200
        except Exception:
            return False
