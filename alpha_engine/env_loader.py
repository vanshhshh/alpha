from __future__ import annotations

"""Minimal local .env loader for repo-scoped secrets."""

import os
from pathlib import Path

_LOADED_PATHS: set[Path] = set()


def load_local_env() -> None:
    """Load environment variables from a local .env file without overwriting existing values."""

    repo_root = Path(__file__).resolve().parents[1]
    candidate_paths = (
        Path.cwd() / ".env",
        repo_root / ".env",
    )
    for path in candidate_paths:
        resolved = path.resolve()
        if resolved in _LOADED_PATHS or not resolved.exists() or not resolved.is_file():
            continue
        for line in resolved.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            key, value = stripped.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
        _LOADED_PATHS.add(resolved)
