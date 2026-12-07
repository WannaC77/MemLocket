"""Thin, fail-open integration adapters for MemLocket.

Public names are imported lazily so using the zero-dependency MCP server does
not require the optional FastAPI/httpx proxy stack to be installed.
"""
from __future__ import annotations

import importlib
from typing import Any

_EXPORTS = {
    "MCPServer": ("memlocket.adapters.mcp_server", "MCPServer"),
    "run_hook_safe": ("memlocket.adapters.hooks_cli", "run_hook_safe"),
    "handle_session_start": ("memlocket.adapters.hooks_cli", "handle_session_start"),
    "handle_prompt_submit": ("memlocket.adapters.hooks_cli", "handle_prompt_submit"),
    "handle_stop": ("memlocket.adapters.hooks_cli", "handle_stop"),
    "parse_hook_payload": ("memlocket.adapters.hooks_cli", "parse_hook_payload"),
    "create_proxy_app": ("memlocket.adapters.proxy", "create_proxy_app"),
    "inject_openai_messages": ("memlocket.adapters.proxy", "inject_openai_messages"),
    "inject_anthropic_system": ("memlocket.adapters.proxy", "inject_anthropic_system"),
    "create_rest_app": ("memlocket.adapters.rest", "create_rest_app"),
}


def __getattr__(name: str) -> Any:
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(importlib.import_module(module_name), attribute)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_EXPORTS})


__all__ = list(_EXPORTS)
