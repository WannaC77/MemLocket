"""Single SDK construction path shared by CLI and adapters."""
from __future__ import annotations

import os
from pathlib import Path

from memlocket.core.vector import Embedder, build_embedder_from_env
from memlocket.paths import default_db_path
from memlocket.sdk import MemLocket


def open_sdk(
    db_path: str | Path | None = None,
    use_jieba: bool | None = None,
    *,
    embedder: Embedder | None = None,
) -> MemLocket:
    """Open MemLocket with shared path, tokenizer, and opt-in embedder rules."""
    if use_jieba is None:
        use_jieba = (os.environ.get("MEMLOCKET_USE_JIEBA") or "").strip().lower() in {
            "1", "true", "yes", "on"
        }
    embedder_init_error: str | None = None
    if embedder is not None:
        chosen_embedder: Embedder | None = embedder
    else:
        try:
            chosen_embedder = build_embedder_from_env()
        except Exception as exc:
            chosen_embedder = None
            embedder_init_error = f"embedder_init_failed:{type(exc).__name__}: {str(exc)[:160]}"
    return MemLocket(
        default_db_path() if db_path is None else db_path,
        embedder=chosen_embedder,
        use_jieba=use_jieba,
        embedder_init_error=embedder_init_error,
    )


__all__ = ["open_sdk"]
