"""Shared filesystem defaults for every MemLocket entry point."""
from __future__ import annotations

import os
from pathlib import Path


def default_db_path() -> Path:
    """Return the single canonical default database path.

    ``MEMLOCKET_DB`` remains the explicit override; otherwise the database
    lives under the user home so commands launched from arbitrary project
    directories still share one memory store.
    """
    configured = (os.environ.get("MEMLOCKET_DB") or "").strip()
    if configured:
        return Path(configured).expanduser()
    return Path.home() / ".memlocket" / "memlocket.db"


__all__ = ["default_db_path"]
