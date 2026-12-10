"""Standard-library MCP JSON-RPC 2.0 stdio server for MemLocket.

The adapter intentionally exposes only on-demand tools and resources. It does
not pretend to provide passive/zero-millisecond interception, never rewrites
SQL, and delegates every storage/privacy decision to :class:`MemLocket`.
"""
from __future__ import annotations

import io
import math
import json
import sys
from copy import deepcopy
from datetime import date, datetime
from enum import Enum

from memlocket import __version__
from memlocket.core.router import discover_dir_vault
from typing import Any, BinaryIO, TextIO

CONTEXT_START = "<!-- MEMLOCKET_CONTEXT_START -->"
CONTEXT_END = "<!-- MEMLOCKET_CONTEXT_END -->"

PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "memlocket"
SERVER_VERSION = __version__

_DEFAULT_L0_VAULTS = ("work", "life", "shared")

_TOOLS: list[dict[str, Any]] = [
    {
        "name": "memory_recall",
        "description": "On-demand glass-box recall. There is no passive 0ms interception.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What the agent wants to recall."},
                "vault_id": {"type": "string"},
                "cwd": {"type": "string"},
                "session_id": {"type": "string"},
                "l0_budget": {"type": "integer", "minimum": 0, "default": 350},
                "total_budget": {"type": "integer", "minimum": 0, "default": 1500},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_remember",
        "description": "Remember a fact directly, stage it into the hot buffer, or run guarded ingest.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "content": {"type": "string", "minLength": 1},
                "vault_id": {"type": "string"},
                "cwd": {"type": "string"},
                "memory_type": {
                    "type": "string",
                    "enum": ["semantic", "episodic", "procedural"],
                    "default": "semantic",
                },
                "privacy_level": {
                    "type": "string",
                    "enum": ["public", "normal", "sensitive"],
                    "default": "normal",
                },
                "context_scope": {"type": "string"},
                "is_pinned": {"type": "boolean", "default": False},
                "ttl_hours": {"type": ["number", "null"]},
                "mode": {
                    "type": "string",
                    "enum": ["direct", "stage", "ingest"],
                    "default": "direct",
                },
                "assistant_text": {"type": "string"},
                "session_id": {"type": "string"},
            },
            "required": ["content"],
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_forget",
        "description": "Cascade hard-delete a memory through the SDK.",
        "inputSchema": {
            "type": "object",
            "properties": {"memory_id": {"type": "string", "minLength": 1}},
            "required": ["memory_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_resolve_conflict",
        "description": "Resolve a pending conflict through the audited governance service.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "conflict_id": {"type": "string", "minLength": 1},
                "decision": {
                    "type": "string",
                    "enum": ["keep_new", "keep_old", "keep_both"],
                },
                "force_pinned": {"type": "boolean", "default": False},
            },
            "required": ["conflict_id", "decision"],
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_switch_vault",
        "description": "Switch this MCP session's default vault, optionally creating it.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vault_id": {"type": "string", "minLength": 1},
                "create_if_missing": {"type": "boolean", "default": False},
                "parent_vault": {"type": ["string", "null"]},
                "description": {"type": "string"},
            },
            "required": ["vault_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_inspect",
        "description": "Inspect governance state. Recent changes hide sensitive memories by default.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "view": {
                    "type": "string",
                    "enum": ["conflicts", "recent", "needs_review", "vaults", "audit", "pin_suggestions"],
                },
                "vault_id": {"type": "string"},
                "days": {"type": "integer", "minimum": 0},
                "limit": {"type": "integer", "minimum": 1, "maximum": 1000, "default": 100},
            },
            "required": ["view"],
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_validate",
        "description": "Mark a procedural memory as freshly validated after review.",
        "inputSchema": {
            "type": "object",
            "properties": {"memory_id": {"type": "string", "minLength": 1}},
            "required": ["memory_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_reinforce",
        "description": "Record an explicit real-use confirmation for a memory.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "memory_id": {"type": "string", "minLength": 1},
                "weight": {"type": "number", "minimum": 0, "default": 1.0},
                "reason": {"type": "string", "default": "explicit"},
            },
            "required": ["memory_id"],
            "additionalProperties": False,
        },
    },
]

# --- Scope guard: DSH sidecar boundary ---------------------------------------
# MemLocket runs *next to* the harness, not *inside* it: separate process,
# separate SQLite file (~/.memlocket/memlocket.db), separate recall pipeline.
# The harness main-memory path is:
#     write -> memory_review_submit (dsh-memory-plus gate) / memory_remember
#     read  -> system-prompt section rendered by dsh-memory-plus
# These tools deliberately share the short names memory_recall / memory_remember
# / memory_forget, so without an explicit note the model can "successfully"
# persist a fact into the observation dataset and still lose it for the session.
# That is a routing error, not a storage error. Stamp every description so the
# boundary stays visible exactly where the choice is made.
_TOOL_SCOPE_NOTE = (
    "SCOPE: MemLocket observation sidecar (mcp__memlocket__*). Data lives only in "
    "~/.memlocket/memlocket.db: it never enters the DSH system prompt and is not read "
    "by dsh-plugin-memory / dsh-memory-plus. Use for vault inspection, dataset "
    "collection (e.g. for Antigravity), or when the user explicitly asks for "
    "MemLocket. For memory the harness should actually remember, use the unprefixed "
    "memory_remember / memory_review_submit tools; writing here does not persist it "
    "for the session."
)

for _tool in _TOOLS:
    _desc = str(_tool.get("description", "")).strip()
    if _TOOL_SCOPE_NOTE not in _desc:
        _tool["description"] = f"{_desc} {_TOOL_SCOPE_NOTE}".strip()


def _json_default(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Enum):
        return value.value
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=_json_default)


def _dump(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {key: _dump(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_dump(item) for item in value]
    return value


def _contains_sensitive(value: Any) -> bool:
    """Recursively detect sensitive data in SDK-shaped inspect payloads."""
    if isinstance(value, dict):
        level = value.get("privacy_level")
        if str(getattr(level, "value", level) or "").lower() == "sensitive":
            return True
        return any(_contains_sensitive(child) for child in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_sensitive(child) for child in value)
    return False


class MCPServer:
    """A small, dependency-free MCP server with two resource classes."""

    def __init__(self, sdk: Any, default_vault: str = "work", llm: Any | None = None) -> None:
        self.sdk = sdk
        self.active_vault = (default_vault or "work").strip("/")
        self.llm = llm

    # ------------------------------------------------------------------
    # JSON-RPC dispatch
    # ------------------------------------------------------------------
    def handle_message(self, msg: dict) -> dict | None:
        """Handle one decoded JSON-RPC message without ever raising to the loop."""
        if not isinstance(msg, dict):
            return self._error_response(None, -32600, "Invalid Request")
        if "jsonrpc" in msg and msg.get("jsonrpc") != "2.0":
            return self._error_response(msg.get("id"), -32600, "Invalid Request")

        is_notification = "id" not in msg
        request_id = msg.get("id")
        method = msg.get("method")
        if not isinstance(method, str) or not method:
            if is_notification:
                return None
            return self._error_response(request_id, -32600, "Invalid Request")

        params = msg.get("params")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            if is_notification:
                return None
            return self._error_response(request_id, -32602, "Invalid params")

        try:
            if method == "initialize":
                result = {
                    "protocolVersion": PROTOCOL_VERSION,
                    "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                    "capabilities": {"tools": {}, "resources": {}},
                }
            elif method in {"notifications/initialized", "notifications/cancelled"}:
                return None
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": deepcopy(_TOOLS)}
            elif method == "tools/call":
                result = self._call_tool(params)
            elif method == "resources/list":
                result = {"resources": self._list_resources()}
            elif method == "resources/templates/list":
                result = {
                    "resourceTemplates": [
                        {
                            "uriTemplate": "memory://l0/{vault}",
                            "name": "L0 rules and hot buffer",
                            "description": "Pinned L0 rules plus the staging hot buffer for any existing vault.",
                            "mimeType": "application/json",
                        }
                    ]
                }
            elif method == "resources/read":
                result = self._read_resource(params)
            else:
                if is_notification:
                    return None
                return self._error_response(request_id, -32601, f"Method not found: {method}")
        except Exception as exc:
            if is_notification:
                return None
            # A bad tool/resource argument is a regular JSON-RPC invalid-params
            # error. Business exceptions from tools are handled separately below.
            code = -32602 if isinstance(exc, (KeyError, TypeError, ValueError)) else -32603
            return self._error_response(request_id, code, f"{type(exc).__name__}: {exc}")

        if is_notification:
            return None
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    @staticmethod
    def _error_response(request_id: Any, code: int, message: str) -> dict:
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": code, "message": message},
        }

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------
    def _call_tool(self, params: dict) -> dict:
        name = params.get("name")
        arguments = params.get("arguments", params.get("args", {}))
        if not isinstance(name, str) or not name:
            raise KeyError("tools/call requires a tool name")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            raise TypeError("tools/call arguments must be an object")

        handlers = {
            "memory_recall": self._tool_memory_recall,
            "memory_remember": self._tool_memory_remember,
            "memory_forget": self._tool_memory_forget,
            "memory_resolve_conflict": self._tool_memory_resolve_conflict,
            "memory_switch_vault": self._tool_memory_switch_vault,
            "memory_inspect": self._tool_memory_inspect,
            "memory_validate": self._tool_memory_validate,
            "memory_reinforce": self._tool_memory_reinforce,
        }
        handler = handlers.get(name)
        if handler is None:
            return self._tool_text({"error": f"Unknown tool: {name}"}, is_error=True)
        try:
            payload = handler(arguments)
        except Exception as exc:
            # Tool failures are data, not a crash. This lets an agent recover
            # and keeps the MCP stdio loop alive.
            return self._tool_text(
                {"error": f"{type(exc).__name__}: {exc}", "tool": name},
                is_error=True,
            )
        return self._tool_text(payload, is_error=False)

    @staticmethod
    def _tool_text(payload: Any, *, is_error: bool) -> dict:
        text = payload if isinstance(payload, str) else _json_dumps(payload)
        return {
            "content": [{"type": "text", "text": text}],
            "isError": bool(is_error),
        }

    def _resolve_vault(self, vault_id: str | None, cwd: str | None, session_id: str | None) -> str:
        if vault_id and str(vault_id).strip():
            route = self.sdk.router.route("", vault_id=str(vault_id).strip("/"), cwd=cwd, session_id=session_id)
            return route.primary_vault
        if cwd:
            route = self.sdk.router.route("", vault_id=None, cwd=cwd, session_id=session_id)
            if route.source != "fallback":
                return route.primary_vault
        return self.active_vault or "work"

    def _tool_memory_recall(self, args: dict) -> dict:
        query = str(args.get("query", ""))
        vault_id = str(args.get("vault_id") or "").strip().strip("/")
        cwd = args.get("cwd")
        session_id = args.get("session_id")
        kwargs: dict[str, Any] = {
            "l0_budget": max(0, int(args.get("l0_budget", 350))),
            "total_budget": max(0, int(args.get("total_budget", 1500))),
        }
        if vault_id:
            kwargs["vault_id"] = vault_id
        elif cwd:
            # Preserve dir_binding in the SDK route instead of flattening it
            # to an explicit active-vault override.
            kwargs["cwd"] = cwd
            if discover_dir_vault(cwd) is None:
                kwargs["vault_id"] = self.active_vault or "work"
        else:
            kwargs["vault_id"] = self.active_vault or "work"
        if session_id:
            kwargs["session_id"] = session_id
        pack = self.sdk.pack(query=query, **kwargs)
        return {
            "rendered_context": pack.rendered_context,
            "report": _dump(pack.report),
        }

    def _tool_memory_remember(self, args: dict) -> Any:
        content = str(args.get("content", "")).strip()
        if not content:
            raise ValueError("content must not be empty")
        vault = self._resolve_vault(args.get("vault_id"), args.get("cwd"), args.get("session_id"))
        mode = str(args.get("mode") or "direct").lower()
        session_id = str(args.get("session_id") or "")
        if mode == "direct":
            item = self.sdk.add(
                content=content,
                vault_id=vault,
                memory_type=str(args.get("memory_type") or "semantic"),
                privacy_level=str(args.get("privacy_level") or "normal"),
                context_scope=str(args.get("context_scope") or ""),
                is_pinned=bool(args.get("is_pinned", False)),
                ttl_hours=args.get("ttl_hours"),
                source_session=session_id,
            )
            return _dump(item)
        if mode == "stage":
            return _dump(self.sdk.stage(content, vault_id=vault, source_session=session_id))
        if mode == "ingest":
            result = self.sdk.ingest_turn(
                user_text=content,
                assistant_text=str(args.get("assistant_text") or ""),
                vault_id=vault,
                cwd=args.get("cwd"),
                session_id=session_id or None,
                llm=self.llm,
            )
            return _dump(result)
        raise ValueError(f"Unsupported memory_remember mode: {mode}")

    def _tool_memory_forget(self, args: dict) -> dict:
        memory_id = str(args.get("memory_id", "")).strip()
        if not memory_id:
            raise ValueError("memory_id is required")
        return {"memory_id": memory_id, "deleted": bool(self.sdk.forget(memory_id))}

    def _tool_memory_resolve_conflict(self, args: dict) -> dict:
        conflict_id = str(args.get("conflict_id", "")).strip()
        decision = str(args.get("decision", "")).strip()
        if not conflict_id:
            raise ValueError("conflict_id is required")
        if decision not in {"keep_new", "keep_old", "keep_both"}:
            raise ValueError("decision must be keep_new, keep_old, or keep_both")
        return _dump(
            self.sdk.resolve_conflict(
                conflict_id=conflict_id,
                decision=decision,
                force_pinned=bool(args.get("force_pinned", False)),
            )
        )

    def _tool_memory_switch_vault(self, args: dict) -> dict:
        vault_id = str(args.get("vault_id", "")).strip().strip("/")
        if not vault_id:
            raise ValueError("vault_id is required")
        create_if_missing = bool(args.get("create_if_missing", False))
        existing = {
            str(row.get("vault_id"))
            for row in self.sdk.db.list_vaults()
            if isinstance(row, dict)
        }
        created = False
        if create_if_missing and vault_id not in existing:
            self.sdk.create_vault(
                vault_id,
                parent_vault=args.get("parent_vault"),
                description=str(args.get("description") or ""),
            )
            created = True
        elif vault_id not in existing:
            raise KeyError(f"Vault not found: {vault_id} (set create_if_missing=true)")
        self.active_vault = vault_id
        return {"active_vault": self.active_vault, "created": created}

    def _tool_memory_inspect(self, args: dict) -> dict:
        view = str(args.get("view", "")).strip()
        vault_id = args.get("vault_id")
        days = int(args.get("days", 7 if view == "recent" else 90))
        limit = max(1, min(int(args.get("limit", 100)), 1000))
        if view == "conflicts":
            items = self.sdk.list_conflicts(vault_id=vault_id)
        elif view == "recent":
            # The public inspection surface deliberately has no sensitive
            # opt-in switch. Secrets never leak merely because an agent asks.
            items = self.sdk.list_recent_changes(
                days=max(0, days), vault_id=vault_id, include_sensitive=False
            )
        elif view == "needs_review":
            items = self.sdk.list_needs_review(
                review_days=max(0, days), vault_id=vault_id
            )
        elif view == "pin_suggestions":
            items = self.sdk.suggest_pins(
                vault_id=vault_id,
                include_sensitive=False,
                limit=limit,
            )
        elif view == "vaults":
            items = self.sdk.db.list_vaults()
        elif view == "audit":
            # Audit query_text can contain raw user turns. Return a safe
            # metadata summary by default instead of serializing the ledger.
            raw_items = self.sdk.db.list_audit_logs(vault_id=vault_id, limit=limit)
            items = [
                {
                    key: record.get(key)
                    for key in ("log_id", "event_type", "vault_id", "latency_ms", "created_at")
                }
                for record in raw_items
            ]
        else:
            raise ValueError(f"Unsupported inspect view: {view}")

        dumped = _dump(items)
        if view in {"conflicts", "recent", "needs_review", "pin_suggestions"}:
            dumped = [item for item in dumped if not _contains_sensitive(item)]
        if isinstance(dumped, list):
            dumped = dumped[:limit]
        return {"view": view, "count": len(dumped), "items": dumped}


    # ------------------------------------------------------------------
    # Resources
    # ------------------------------------------------------------------
    def _tool_memory_validate(self, args: dict) -> dict:
        memory_id = str(args.get("memory_id", "")).strip()
        if not memory_id:
            raise ValueError("memory_id is required")
        return {"memory_id": memory_id, "validated": bool(self.sdk.mark_validated(memory_id))}

    def _tool_memory_reinforce(self, args: dict) -> dict:
        memory_id = str(args.get("memory_id", "")).strip()
        if not memory_id:
            raise ValueError("memory_id is required")
        try:
            weight = float(args.get("weight", 1.0))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("weight must be a finite number >= 0") from exc
        if not math.isfinite(weight):
            raise ValueError("weight must be a finite number >= 0")
        if weight < 0:
            raise ValueError("weight must be a finite number >= 0")
        return _dump(
            self.sdk.reinforce(
                memory_id,
                weight=weight,
                reason=str(args.get("reason") or "explicit"),
            )
        )

    def _list_resources(self) -> list[dict[str, Any]]:
        resources: list[dict[str, Any]] = []
        for row in self.sdk.db.list_vaults():
            vault = str(row.get("vault_id") or "").strip("/")
            if not vault:
                continue
            resources.append(
                {
                    "uri": f"memory://l0/{vault}",
                    "name": f"L0 rules and hot buffer ({vault})",
                    "description": "Pinned L0 rules plus the five-minute staging hot buffer.",
                    "mimeType": "application/json",
                }
            )
        resources.append(
            {
                "uri": "memory://conflicts",
                "name": "Pending conflicts",
                "description": "All pending governance conflicts from the SDK.",
                "mimeType": "application/json",
            }
        )
        return resources

    def _read_resource(self, params: dict) -> dict:
        uri = str(params.get("uri", "")).strip()
        if uri == "memory://conflicts":
            payload: Any = [
                item
                for item in _dump(self.sdk.list_conflicts())
                if not _contains_sensitive(item)
            ]
        elif uri.startswith("memory://l0/"):
            vault = uri[len("memory://l0/") :].strip("/")
            if not vault:
                raise ValueError("L0 resource requires a vault")
            vaults = {
                str(row.get("vault_id"))
                for row in self.sdk.db.list_vaults()
                if isinstance(row, dict)
            }
            if vault not in vaults:
                raise KeyError(f"Vault not found: {vault}")
            pack = self.sdk.pack("", vault_id=vault, total_budget=350)
            payload = {
                "uri": uri,
                "vault": pack.report.vault,
                "rendered_context": pack.rendered_context,
                "l0_items": _dump(pack.l0_items),
                "report": _dump(pack.report),
            }
        else:
            raise KeyError(f"Unknown resource URI: {uri}")
        return {
            "contents": [
                {
                    "uri": uri,
                    "mimeType": "application/json",
                    "text": _json_dumps(payload),
                }
            ]
        }

    # ------------------------------------------------------------------
    # stdio framing
    # ------------------------------------------------------------------
    def serve_stdio(self, in_stream: TextIO | BinaryIO, out_stream: TextIO | BinaryIO) -> None:
        """Serve newline-delimited JSON or Content-Length framed messages.

        The response framing follows the request framing. Parse failures are
        reported as JSON-RPC errors and never terminate the loop.
        """
        reader = _StreamReader(in_stream)
        while True:
            try:
                first_line = reader.readline()
            except Exception:
                break
            if first_line == "":
                break
            line = first_line.strip()
            if not line:
                continue

            frame = "ndjson"
            body = line
            if line.lower().startswith("content-length:"):
                frame = "content-length"
                try:
                    length = int(line.split(":", 1)[1].strip())
                except (TypeError, ValueError):
                    self._write_message(
                        out_stream,
                        self._error_response(None, -32700, "Invalid Content-Length"),
                        frame="ndjson",
                    )
                    continue
                # Consume the remaining headers up to the required blank line.
                while True:
                    header_line = reader.readline()
                    if header_line in {"", "\r\n", "\n"}:
                        break
                try:
                    body = reader.read_exact_utf8_bytes(max(0, length))
                except Exception:
                    break

            try:
                message = json.loads(body)
            except Exception:
                self._write_message(
                    out_stream,
                    self._error_response(None, -32700, "Parse error"),
                    frame=frame,
                )
                continue

            if isinstance(message, list):
                responses = [
                    response
                    for item in message
                    if (response := self.handle_message(item)) is not None
                ]
                if responses:
                    self._write_message(out_stream, responses, frame=frame)
                continue

            try:
                response = self.handle_message(message)  # type: ignore[arg-type]
            except Exception as exc:  # Defensive final barrier.
                response = self._error_response(None, -32603, f"Internal error: {exc}")
            if response is not None:
                self._write_message(out_stream, response, frame=frame)

    @staticmethod
    def _write_message(out_stream: TextIO | BinaryIO, message: Any, frame: str = "ndjson") -> None:
        text = json.dumps(message, ensure_ascii=False, separators=(",", ":"))
        if frame == "content-length":
            encoded = text.encode("utf-8")
            header = f"Content-Length: {len(encoded)}\r\n\r\n"
            data = header.encode("utf-8") + encoded
        else:
            data = (text + "\n").encode("utf-8")

        if isinstance(out_stream, (io.BufferedIOBase, io.RawIOBase, io.BytesIO)):
            out_stream.write(data)  # type: ignore[arg-type]
        else:
            try:
                out_stream.write(data.decode("utf-8"))  # type: ignore[arg-type]
            except TypeError:
                out_stream.write(data)  # type: ignore[arg-type]
        try:
            out_stream.flush()  # type: ignore[attr-defined]
        except Exception:
            pass


class _StreamReader:
    """Read text or bytes streams while presenting decoded UTF-8 text."""

    def __init__(self, stream: Any) -> None:
        self.stream = stream
        self.binary: bool | None = None

    def readline(self) -> str:
        value = self.stream.readline()
        if isinstance(value, bytes):
            self.binary = True
            return value.decode("utf-8", errors="replace")
        self.binary = False
        return str(value)

    def read_exact_utf8_bytes(self, byte_length: int) -> str:
        if byte_length <= 0:
            return ""
        if self.binary:
            data = self.stream.read(byte_length)
            if isinstance(data, bytes):
                return data.decode("utf-8", errors="replace")
            return str(data)
        # StringIO has no byte-oriented read(). Read one character at a time so
        # Content-Length remains correct for non-ASCII JSON payloads.
        chars: list[str] = []
        used = 0
        while used < byte_length:
            char = self.stream.read(1)
            if char == "":
                break
            if isinstance(char, bytes):
                char = char.decode("utf-8", errors="replace")
            chars.append(char)
            used += len(char.encode("utf-8"))
        return "".join(chars)


__all__ = [
    "MCPServer",
    "PROTOCOL_VERSION",
    "SERVER_NAME",
    "SERVER_VERSION",
    "CONTEXT_START",
    "CONTEXT_END",
]


if __name__ == "__main__":  # pragma: no cover - exercised through the CLI
    from memlocket.factory import open_sdk

    _sdk = open_sdk()
    try:
        MCPServer(_sdk).serve_stdio(
            getattr(sys.stdin, "buffer", sys.stdin),
            getattr(sys.stdout, "buffer", sys.stdout),
        )
    finally:
        _sdk.close()
