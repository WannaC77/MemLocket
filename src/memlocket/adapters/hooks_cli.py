"""Fail-open lifecycle hook handlers for Claude Code, Codex, Antigravity, etc.

Every command path is intentionally non-blocking from the host agent's point of
view: :func:`run_hook_safe` catches *any* failure and returns exit code 0 while
placing a short diagnostic on stderr.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, date
from enum import Enum
from pathlib import Path
from typing import Any, Callable, TextIO

from memlocket import MemLocket
from memlocket.core.ingest import prefilter_turn
from memlocket.core.llm import LLMConfig
from memlocket.factory import open_sdk

HookCallable = Callable[..., Any]
HookResult = tuple[int, str, str]


def _json_default(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Enum):
        return value.value
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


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


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=_json_default)


def _route(
        sdk: MemLocket,
        user_text: str,
        *,
        cwd: str | None,
        vault_id: str | None,
        session_id: str | None,
        mixed_secondary: str | None = None,
    ):
        return sdk.router.route(
            user_text,
            vault_id=vault_id,
            cwd=cwd,
            session_id=session_id,
            mixed_secondary=mixed_secondary,
        )
    

def handle_session_start(
    db_path: str | Path | None,
    cwd: str | None = None,
    vault_id: str | None = None,
    output_format: str = "text",
    use_jieba: bool | None = None,
) -> str:
    """Build the system-context injection for a newly started agent session."""
    fmt = (output_format or "text").strip().lower()
    if fmt not in {"text", "json"}:
        raise ValueError("output_format must be 'text' or 'json'")

    with open_sdk(db_path, use_jieba=use_jieba) as sdk:
        # SDK.pack() performs the same router.route() call internally, so the
        # report preserves whether the vault came from an explicit id, a
        # .memlocket-vault directory binding, or the deterministic fallback.
        pack = sdk.pack("", vault_id=vault_id, cwd=cwd, l0_budget=350)
        vault = pack.report.vault
        conflicts = sdk.list_conflicts(vault_id=vault)
        conflict_count = len(conflicts)
        report = _dump(pack.report)
        # Keep the report honest about the route that produced this pack.
        report["route_source"] = pack.report.route_source

        if fmt == "json":
            return _json_dumps(
                {
                    "vault": vault,
                    "route_source": pack.report.route_source,
                    "rendered_context": pack.rendered_context,
                    "pending_conflicts_count": conflict_count,
                    "report": report,
                }
            )

        text = (pack.rendered_context or "").strip()
        if conflict_count:
            text += (
                "\n\n## Pending MemLocket Conflicts\n"
                f"- {conflict_count} conflict(s) require explicit user review before assuming either version."
            )
        return text


def handle_prompt_submit(
    db_path: str | Path | None,
    user_text: str,
    cwd: str | None = None,
    vault_id: str | None = None,
    session_id: str | None = None,
    stage_hot: bool = True,
    mixed_secondary: str | None = None,
    use_jieba: bool | None = None,
) -> dict[str, Any]:
    """Prefilter a prompt, recall glass-box context, and stage the hot turn."""
    text = user_text or ""
    with open_sdk(db_path, use_jieba=use_jieba) as sdk:
        prefilter = prefilter_turn(text)
        route = _route(
            sdk,
            text,
            cwd=cwd,
            vault_id=vault_id,
            session_id=session_id,
            mixed_secondary=mixed_secondary,
        )
        vault = route.primary_vault

        if prefilter.action == "no_write" or route.is_incognito:
            return {
                "action": "no_write",
                "vault": vault,
                "injected_context": "",
            }
        if prefilter.action == "skip_noise":
            return {
                "action": "skip_noise",
                "vault": vault,
                "injected_context": "",
                "reason": prefilter.reason,
            }

        pack = sdk.retriever.pack(text, route=route)
        if stage_hot:
            sdk.stage(
                text,
                vault_id=vault,
                source_session=session_id or "",
            )
        return {
            "action": "ingest",
            "vault": vault,
            "injected_context": pack.rendered_context,
            "report": _dump(pack.report),
        }



def _text_from_hook_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
                elif isinstance(part.get("content"), str):
                    parts.append(part["content"])
        return "\n".join(parts)
    return ""


def _extract_last_exchange_from_transcript(path: str | Path | None) -> tuple[str, str]:
    """Safely read the tail of a Claude Code JSONL transcript (fail-open)."""
    if not path:
        return "", ""
    try:
        transcript = Path(path).expanduser()
        if not transcript.is_file():
            return "", ""
        size = transcript.stat().st_size
        with transcript.open("rb") as handle:
            if size > 2 * 1024 * 1024:
                handle.seek(size - 2 * 1024 * 1024)
                handle.readline()
            raw = handle.read().decode("utf-8", errors="ignore")
        last_user = ""
        last_assistant = ""
        for line in raw.splitlines():
            try:
                record = json.loads(line)
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
            if not isinstance(record, dict):
                continue
            message = record.get("message") if isinstance(record.get("message"), dict) else record
            role = str(message.get("role") or record.get("type") or "").lower()
            content = message.get("content", record.get("content"))
            text = _text_from_hook_content(content).strip()
            if not text:
                continue
            if role == "user":
                last_user = text[:16000]
                last_assistant = ""
            elif role == "assistant" and last_user:
                last_assistant = text[:16000]
        return last_user, last_assistant
    except Exception:
        return "", ""


def handle_stop(
    db_path: str | Path | None,
    user_text: str,
    assistant_text: str = "",
    cwd: str | None = None,
    vault_id: str | None = None,
    session_id: str | None = None,
    source_msg_id: str = "",
    enable_llm: bool = False,
    llm: Any | None = None,
    transcript_path: str | Path | None = None,
    use_jieba: bool | None = None,
) -> dict[str, Any]:
    """Close a turn, either staging locally or running guarded LLM ingest."""
    text = user_text or ""
    reply = assistant_text or ""
    if transcript_path and (not text.strip() or not reply.strip()):
        transcript_user, transcript_assistant = _extract_last_exchange_from_transcript(transcript_path)
        if not text.strip():
            text = transcript_user
        if not reply.strip():
            reply = transcript_assistant
    with open_sdk(db_path, use_jieba=use_jieba) as sdk:
        prefilter = prefilter_turn(text, reply)
        route = _route(
            sdk,
            text,
            cwd=cwd,
            vault_id=vault_id,
            session_id=session_id,
        )
        vault = route.primary_vault
        prefilter_payload = _dump(prefilter)

        if prefilter.action == "no_write" or route.is_incognito:
            return {
                "action": "no_write",
                "vault": vault,
                "prefilter": prefilter_payload,
                "reason": (
                    "router_incognito_gate"
                    if route.is_incognito and prefilter.action != "no_write"
                    else prefilter.reason
                ),
            }
        if prefilter.action == "skip_noise":
            return {
                "action": "skip_noise",
                "vault": vault,
                "prefilter": prefilter_payload,
                "reason": prefilter.reason,
            }

        # An environment configured with a key is still not enough by itself:
        # MEMLOCKET_ENABLE_LLM must explicitly opt in. Otherwise local/offline
        # mode remains the safe default.
        env_opt_in = (os.environ.get("MEMLOCKET_ENABLE_LLM", "").strip().lower()
                      in {"1", "true", "yes", "on"})
        has_key = bool(LLMConfig.from_env().api_key)
        use_llm = bool(enable_llm or (env_opt_in and has_key))

        if use_llm:
            result = sdk.ingest_turn(
                user_text=text,
                assistant_text=reply,
                vault_id=vault,
                cwd=cwd,
                session_id=session_id,
                source_msg_id=source_msg_id,
                llm=llm,
            )
            return {
                "action": "ingest",
                "vault": result.vault_id or vault,
                "prefilter": _dump(result.prefilter),
                "result": _dump(result),
            }

        sdk.stage(
            text,
            vault_id=vault,
            source_session=session_id or "",
            source_msg_id=source_msg_id,
        )
        return {
            "action": "stage",
            "vault": vault,
            "prefilter": prefilter_payload,
            "staged": True,
        }


# ---------------------------------------------------------------------------
# stdin / safe invocation helpers
# ---------------------------------------------------------------------------
def parse_hook_payload(
    data: str | bytes | None = None,
    *,
    stream: TextIO | Any | None = None,
) -> dict[str, Any]:
    """Parse a Claude Code / Codex / generic lifecycle hook JSON payload.

    Empty input is a valid empty payload. Malformed JSON raises so the caller
    can convert it into a fail-open diagnostic instead of corrupting memory.
    """
    if stream is not None and data is None:
        data = stream.read()
    if data is None:
        return {}
    if isinstance(data, bytes):
        text = data.decode("utf-8-sig")
    else:
        text = str(data).lstrip("\ufeff")
    if not text.strip():
        return {}
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("hook payload must be a JSON object")
    return value


# Friendly aliases for host templates.
read_hook_payload = parse_hook_payload
parse_hook_stdin = parse_hook_payload


def _coerce_payload(text: str | bytes | None = None) -> dict[str, Any]:
    if text is None:
        return {}
    return parse_hook_payload(text)


def _first_value(mapping: dict[str, Any], names: tuple[str, ...], default: Any = None) -> Any:
    for name in names:
        if name in mapping and mapping[name] is not None:
            value = mapping[name]
            if value != "":
                return value
    return default


def run_hook_safe(
    hook: str | HookCallable | None = None,
    db_path: str | Path | None = None,
    *args: Any,
    action: str | None = None,
    hook_name: str | None = None,
    hook_action: str | None = None,
    stdin_text: str | bytes | None = None,
    input_text: str | bytes | None = None,
    stdin_stream: TextIO | Any | None = None,
    stdin: TextIO | Any | None = None,
    input_stream: TextIO | Any | None = None,
    payload: dict[str, Any] | None = None,
    **kwargs: Any,
) -> HookResult:
    """Invoke a hook with an unconditional exit-code-0 fail-open boundary.

    Accepted call styles include::

        run_hook_safe("session-start", db_path=...)
        run_hook_safe(action="prompt-submit", db_path=..., stdin_text=...)
        run_hook_safe(handle_session_start, db_path=...)

    Returns ``(returncode, stdout, stderr)``. ``returncode`` is always ``0``,
    including for malformed stdin, a corrupt SQLite file, or a missing key.
    """
    selected: str | HookCallable | None = hook_name or hook_action or action or hook
    selected_name = getattr(selected, "__name__", str(selected))
    try:
        if selected is None:
            raise ValueError("a hook action or callable is required")

        if callable(selected):
            result = selected(db_path, *args, **kwargs)
        elif isinstance(selected, str):
            raw_payload = payload
            positional_dict = next((item for item in args if isinstance(item, dict)), None)
            positional_text = next((item for item in args if isinstance(item, str)), None)
            if raw_payload is None and positional_dict is not None:
                raw_payload = positional_dict
            if raw_payload is None:
                if stdin_text is not None or input_text is not None:
                    raw_payload = _coerce_payload(
                        stdin_text if stdin_text is not None else input_text
                    )
                elif positional_text is not None:
                    stripped = positional_text.strip()
                    raw_payload = _coerce_payload(stripped) if stripped.startswith("{") else {"prompt": positional_text}
                else:
                    raw_payload = {}
            stream_source = stdin_stream or stdin or input_stream
            if stream_source is not None:
                stream_payload = parse_hook_payload(stream=stream_source)
                raw_payload = {**stream_payload, **(raw_payload or {})}
            data = raw_payload or {}
            normalized = selected.strip().lower().replace("_", "-")
            if normalized in {"session-start", "sessionstart", "start"}:
                cwd = kwargs.get("cwd") or data.get("cwd")
                vault_id = _first_value(kwargs, ("vault_id",), data.get("vault_id"))
                output_format = _first_value(
                    kwargs,
                    ("output_format", "format"),
                    data.get("output_format", data.get("format", "text")),
                )
                result = handle_session_start(
                    db_path,
                    cwd=cwd,
                    vault_id=vault_id,
                    output_format=str(output_format),
                    use_jieba=kwargs.get("use_jieba"),
                )
            elif normalized in {"prompt-submit", "promptsubmit", "prompt"}:
                user_text = _first_value(
                    kwargs,
                    ("user_text", "prompt", "message", "content"),
                    _first_value(data, ("user_text", "prompt", "message", "content"), ""),
                )
                cwd = kwargs.get("cwd") or data.get("cwd")
                vault_id = _first_value(kwargs, ("vault_id",), data.get("vault_id"))
                session_id = _first_value(kwargs, ("session_id",), data.get("session_id"))
                mixed_secondary = _first_value(kwargs, ("mixed_secondary", "secondary_vault"), data.get("mixed_secondary", data.get("secondary_vault")))
                stage_hot = kwargs.get("stage_hot", data.get("stage_hot", True))
                result = handle_prompt_submit(
                    db_path,
                    str(user_text or ""),
                    cwd=cwd,
                    vault_id=vault_id,
                    session_id=session_id,
                    stage_hot=bool(stage_hot),
                    mixed_secondary=mixed_secondary,
                    use_jieba=kwargs.get("use_jieba"),
                )
            elif normalized in {"stop", "turn-stop", "turnstop"}:
                user_text = _first_value(
                    kwargs,
                    ("user_text", "prompt", "message", "content"),
                    _first_value(data, ("user_text", "prompt", "message", "content"), ""),
                )
                assistant_text = _first_value(
                    kwargs,
                    ("assistant_text", "response", "assistant_response"),
                    _first_value(
                        data,
                        ("assistant_text", "response", "assistant_response", "reply"),
                        "",
                    ),
                )
                cwd = kwargs.get("cwd") or data.get("cwd")
                vault_id = _first_value(kwargs, ("vault_id",), data.get("vault_id"))
                session_id = _first_value(kwargs, ("session_id",), data.get("session_id"))
                source_msg_id = _first_value(
                    kwargs,
                    ("source_msg_id",),
                    data.get("source_msg_id", data.get("message_id", "")),
                )
                transcript_path = _first_value(kwargs, ("transcript_path",), data.get("transcript_path"))
                enable_llm = bool(
                    kwargs.get("enable_llm") or data.get("enable_llm", False)
                )
                result = handle_stop(
                    db_path,
                    str(user_text or ""),
                    assistant_text=str(assistant_text or ""),
                    cwd=cwd,
                    vault_id=vault_id,
                    session_id=session_id,
                    source_msg_id=str(source_msg_id or ""),
                    enable_llm=enable_llm,
                    llm=kwargs.get("llm"),
                    transcript_path=transcript_path,
                    use_jieba=kwargs.get("use_jieba"),
                )
            else:
                raise ValueError(f"unsupported hook action: {selected}")
        else:
            raise TypeError("hook must be a string action or callable")

        output = result if isinstance(result, str) else _json_dumps(result)
        return 0, output, ""
    except BaseException as exc:  # Fail-open even on damaged stdin/db/permissions.
        message = (
            f"MemLocket hook fail-open ({selected_name}): "
            f"{type(exc).__name__}: {exc}"
        )
        return 0, "", message


__all__ = [
    "handle_session_start",
    "handle_prompt_submit",
    "handle_stop",
    "run_hook_safe",
    "parse_hook_payload",
    "parse_hook_stdin",
    "read_hook_payload",
]
