"""LangGraph/LangChain tool adapter for MemLocket's local REST surface.

The file uses only the Python standard library for transport, so it runs even
when the optional LangGraph packages are not installed. If langchain_core is
present, the functions are decorated as normal LangChain tools.
"""
from __future__ import annotations

import json
import os
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

try:  # Optional integration; the example remains runnable without LangGraph.
    from langchain_core.tools import tool  # type: ignore
except ImportError:  # pragma: no cover - offline example fallback
    def tool(function):  # type: ignore
        return function


BASE_URL = os.environ.get("MEMLOCKET_REST_URL", "http://127.0.0.1:8766").rstrip("/")


def _request(method: str, path: str, payload: dict[str, Any] | None = None) -> Any:
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = Request(
        BASE_URL + path,
        data=data,
        method=method,
        headers={"Accept": "application/json", "Content-Type": "application/json"},
    )
    with urlopen(request, timeout=10) as response:
        return json.loads(response.read().decode("utf-8"))


@tool
def memory_recall(query: str, vault_id: str | None = None, session_id: str | None = None) -> dict[str, Any]:
    """Recall a privacy-gated, explainable MemLocket context pack."""
    payload: dict[str, Any] = {"query": query}
    if vault_id:
        payload["vault_id"] = vault_id
    if session_id:
        payload["session_id"] = session_id
    return _request("POST", "/v1/pack", payload)


@tool
def memory_remember(
    content: str,
    vault_id: str = "work",
    memory_type: str = "semantic",
    privacy_level: str = "normal",
    is_pinned: bool = False,
) -> dict[str, Any]:
    """Store one explicit memory through the guarded SDK write path."""
    return _request(
        "POST",
        "/v1/memories",
        {
            "content": content,
            "vault_id": vault_id,
            "memory_type": memory_type,
            "privacy_level": privacy_level,
            "is_pinned": is_pinned,
        },
    )


@tool
def memory_conflicts(vault_id: str | None = None) -> list[dict[str, Any]]:
    """List pending conflicts that require explicit arbitration."""
    query = "" if not vault_id else "?" + urlencode({"vault_id": vault_id})
    return _request("GET", "/v1/conflicts" + query)


@tool
def memory_forget(memory_id: str) -> dict[str, Any]:
    """Cascade-delete one memory, including links and indexes."""
    return _request("DELETE", f"/v1/memories/{memory_id}")


@tool
def memory_validate(memory_id: str) -> dict[str, Any]:
    """Mark a stale procedural memory as reviewed now."""
    return _request("POST", f"/v1/reviews/{memory_id}/validate")


TOOLS = [memory_recall, memory_remember, memory_conflicts, memory_forget, memory_validate]

if __name__ == "__main__":
    print("MemLocket LangGraph tools:", ", ".join(getattr(item, "name", getattr(item, "__name__", "tool")) for item in TOOLS))
    print("REST endpoint:", BASE_URL)
