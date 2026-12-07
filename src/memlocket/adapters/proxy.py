"""Fail-open OpenAI/Anthropic local reverse proxy with true SSE passthrough.

Memory failures never prevent the upstream model request. The proxy is a thin
adapter: recall, staging, and ingestion are delegated to the MemLocket SDK.
"""
from __future__ import annotations

from contextlib import AsyncExitStack, asynccontextmanager
import codecs
import asyncio
import copy
import inspect
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

import httpx
from fastapi import BackgroundTasks, FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from memlocket.core.ingest import prefilter_turn
from memlocket.core.models import MemoryStatus

logger = logging.getLogger(__name__)

CONTEXT_START = "<!-- MEMLOCKET_CONTEXT_START -->"
CONTEXT_END = "<!-- MEMLOCKET_CONTEXT_END -->"

# Human-readable aliases used by some host integrations.
MEMLOCKET_CONTEXT_START = CONTEXT_START
MEMLOCKET_CONTEXT_END = CONTEXT_END

_CONTEXT_PATTERN = re.compile(
    re.escape(CONTEXT_START) + r".*?" + re.escape(CONTEXT_END),
    re.DOTALL,
)
_TRUTHY = {"1", "true", "yes", "on"}
_MAX_STREAM_ASSISTANT_BYTES = 32 * 1024

_PASS_THROUGH_HEADERS = {
    "authorization",
    "x-api-key",
    "anthropic-version",
    "anthropic-beta",
    "openai-organization",
    "openai-project",
    "user-agent",
}


# ---------------------------------------------------------------------------
# Pure context-injection helpers
# ---------------------------------------------------------------------------
def _strip_context_blocks(text: str) -> str:
    """Remove every old MemLocket block (and orphan marker labels)."""
    value = str(text or "")
    previous = None
    while previous != value:
        previous = value
        value = _CONTEXT_PATTERN.sub("", value)
    value = value.replace(CONTEXT_START, "").replace(CONTEXT_END, "")
    # Do not leave pathological stacks of blank lines behind.
    value = re.sub(r"[ \t]+\n", "\n", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


def ensure_context_block(context_block: str) -> str:
    """Return a context block wrapped in exactly one pair of markers."""
    text = str(context_block or "").strip()
    if not text:
        return ""
    cleaned = _strip_context_blocks(text)
    if not cleaned:
        # Support callers that pass an already-wrapped block.
        match = _CONTEXT_PATTERN.search(text)
        if match:
            match_text = match.group(0)
            cleaned = (
                match_text.replace(CONTEXT_START, "")
                .replace(CONTEXT_END, "")
                .strip()
            )
    if not cleaned:
        return ""
    return f"{CONTEXT_START}\n{cleaned}\n{CONTEXT_END}"


wrap_context_block = ensure_context_block

def _clean_openai_content(content: Any) -> Any:
    if isinstance(content, str):
        return _strip_context_blocks(content)
    if isinstance(content, list):
        cleaned_parts: list[Any] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") in {"text", "input_text"}:
                cleaned_text = _strip_context_blocks(str(part.get("text", "")))
                if cleaned_text:
                    new_part = copy.deepcopy(part)
                    new_part["text"] = cleaned_text
                    cleaned_parts.append(new_part)
            else:
                cleaned_parts.append(copy.deepcopy(part))
        return cleaned_parts
    return copy.deepcopy(content)


def inject_openai_messages(messages: list[dict[str, Any]], context_block: str) -> list[dict[str, Any]]:
    """Deduplicate and inject one context block into the first system message.

    The user's last message is never touched. Existing system content is
    preserved; only prior MemLocket marker blocks are replaced.
    """
    if not isinstance(messages, list):
        raise TypeError("messages must be a list")

    block = ensure_context_block(context_block)
    out: list[dict[str, Any]] = []
    first_system_index: int | None = None
    for original in messages:
        if not isinstance(original, dict):
            raise TypeError("each message must be an object")
        message = copy.deepcopy(original)
        if message.get("role") in {"system", "developer"}:
            if first_system_index is None:
                first_system_index = len(out)
            message["content"] = _clean_openai_content(message.get("content"))
        out.append(message)

    if block:
        if first_system_index is None:
            out.insert(0, {"role": "system", "content": block})
        else:
            message = out[first_system_index]
            content = message.get("content")
            if content is None or content == "":
                message["content"] = block
            elif isinstance(content, str):
                message["content"] = f"{content.rstrip()}\n\n{block}".strip()
            elif isinstance(content, list):
                message["content"] = [
                    *content,
                    {"type": "text", "text": block},
                ]
            else:
                message["content"] = f"{str(content).rstrip()}\n\n{block}".strip()
    return out


def _clean_anthropic_system_parts(system_field: Any) -> Any:
    if isinstance(system_field, str):
        return _strip_context_blocks(system_field)
    if isinstance(system_field, list):
        cleaned: list[Any] = []
        for part in system_field:
            if isinstance(part, str):
                text = _strip_context_blocks(part)
                if text:
                    cleaned.append(text)
            elif isinstance(part, dict):
                if "text" in part or part.get("type") == "text":
                    text = _strip_context_blocks(str(part.get("text", "")))
                    if text:
                        new_part = copy.deepcopy(part)
                        new_part["text"] = text
                        cleaned.append(new_part)
                else:
                    cleaned.append(copy.deepcopy(part))
            else:
                cleaned.append(copy.deepcopy(part))
        return cleaned
    if isinstance(system_field, dict):
        return _clean_anthropic_system_parts([system_field])
    return copy.deepcopy(system_field)


def inject_anthropic_system(system_field: Any, context_block: str) -> Any:
    """Inject a single marked block into None/string/list Anthropic system data.

    ``messages`` is intentionally out of scope for this helper, so the user's
    final turn body is never rewritten.
    """
    block = ensure_context_block(context_block)
    if system_field is None:
        return block or None

    cleaned = _clean_anthropic_system_parts(system_field)
    if isinstance(cleaned, str):
        if not block:
            return cleaned or None
        return f"{cleaned.rstrip()}\n\n{block}".strip() if cleaned.strip() else block

    if isinstance(cleaned, list):
        if not block:
            return cleaned
        return [*cleaned, {"type": "text", "text": block}]

    if cleaned is None:
        return block or None
    if not block:
        return cleaned
    return [str(cleaned), {"type": "text", "text": block}]


def _append_context(kind: str, payload: dict[str, Any], context_block: str) -> dict[str, Any]:
    output = copy.deepcopy(payload)
    if kind == "openai":
        messages = payload.get("messages")
        if not isinstance(messages, list):
            raise ValueError("OpenAI request messages must be a list")
        output["messages"] = inject_openai_messages(messages, context_block)
    elif kind == "anthropic":
        output["system"] = inject_anthropic_system(payload.get("system"), context_block)
    else:
        raise ValueError(f"Unsupported proxy protocol: {kind}")
    return output


# ---------------------------------------------------------------------------
# Request / response helpers
# ---------------------------------------------------------------------------
def _content_to_text(content: Any) -> str:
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
                elif part.get("type") == "input_text" and isinstance(part.get("input_text"), str):
                    parts.append(part["input_text"])
        return "\n".join(parts)
    return ""


def extract_last_user_text(payload: dict[str, Any]) -> str:
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return ""
    for message in reversed(messages):
        if isinstance(message, dict) and message.get("role") == "user":
            return _content_to_text(message.get("content"))
    return ""


def _extract_stream_delta_text(payload: Any) -> str:
    """Extract one assistant delta from an OpenAI or Anthropic SSE JSON frame."""
    if not isinstance(payload, dict):
        return ""
    parts: list[str] = []
    choices = payload.get("choices")
    if isinstance(choices, list):
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta")
            if isinstance(delta, dict):
                content = delta.get("content")
                if isinstance(content, str):
                    parts.append(content)
                elif isinstance(content, list):
                    parts.append(_content_to_text(content))
            # Some OpenAI-compatible providers use the legacy text field.
            legacy_text = choice.get("text")
            if isinstance(legacy_text, str):
                parts.append(legacy_text)
    delta = payload.get("delta")
    if isinstance(delta, dict) and isinstance(delta.get("text"), str):
        parts.append(delta["text"])
    return "".join(part for part in parts if part)


@dataclass
class _StreamCapture:
    """Incremental UTF-8 bounded assistant capture with O(1) append."""

    parts: list[str] = field(default_factory=list)
    used_bytes: int = 0

    def append(self, text: str) -> None:
        if not text:
            return
        remaining = _MAX_STREAM_ASSISTANT_BYTES - self.used_bytes
        if remaining <= 0:
            return
        encoded = text.encode("utf-8")
        if len(encoded) > remaining:
            encoded = encoded[:remaining]
            text = encoded.decode("utf-8", errors="ignore")
            encoded = text.encode("utf-8")
        if text:
            self.parts.append(text)
            self.used_bytes += len(encoded)



def _consume_sse_lines(buffer: str, capture: _StreamCapture) -> str:
    """Parse complete SSE data lines and return the unterminated tail."""
    while "\n" in buffer:
        line, buffer = buffer.split("\n", 1)
        line = line.rstrip("\r").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data or data == "[DONE]":
            continue
        try:
            payload = json.loads(data)
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
        delta_text = _extract_stream_delta_text(payload)
        if delta_text:
            capture.append(delta_text)
    return buffer


def _truthy(value: str | None) -> bool:
    return str(value or "").strip().lower() in _TRUTHY


def _upstream_url(base: str, kind: str) -> str:
    """Append only the protocol suffix while preserving custom provider roots."""
    if not isinstance(base, str) or not base.strip():
        raise ValueError("upstream base URL is required")
    root = base.strip().rstrip("/")
    suffix = "/chat/completions" if kind == "openai" else "/messages"
    from urllib.parse import urlsplit

    path = urlsplit(root).path.rstrip("/")
    if path.endswith(suffix):
        return root
    if not path:
        return root + "/v1" + suffix
    return root + suffix


def _upstream_headers(request: Request, stream: bool) -> dict[str, str]:
    headers: dict[str, str] = {}
    for key, value in request.headers.items():
        if key.lower() in _PASS_THROUGH_HEADERS:
            headers[key] = value
    headers["content-type"] = "application/json"
    headers["accept"] = "text/event-stream" if stream else "application/json"
    headers["accept-encoding"] = "identity"
    return headers


async def _pack_with_timeout(
    sdk: Any,
    *,
    query: str,
    vault_id: str | None,
    cwd: str | None,
    session_id: str | None,
    timeout_seconds: float,
) -> Any:
    """Call the synchronous SDK without letting it block/timeout the event loop."""
    kwargs = {
        "query": query,
        "vault_id": vault_id,
        "cwd": cwd,
        "session_id": session_id,
    }

    async def invoke() -> Any:
        value = await asyncio.to_thread(sdk.pack, **kwargs)
        if inspect.isawaitable(value):
            value = await value
        return value

    return await asyncio.wait_for(invoke(), timeout=max(0.001, timeout_seconds))


def _extract_response_text(kind: str, body: bytes) -> str:
    """Best-effort assistant text extraction for optional background ingest."""
    try:
        data = json.loads(body.decode("utf-8", errors="replace"))
    except Exception:
        return ""
    if not isinstance(data, dict):
        return ""
    if kind == "openai":
        choices = data.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, dict):
                message = first.get("message")
                if isinstance(message, dict):
                    return _content_to_text(message.get("content"))
                return str(first.get("text") or "")
    else:
        content = data.get("content")
        if isinstance(content, list):
            return _content_to_text(content)
        if isinstance(content, str):
            return content
    return ""


async def _after_turn_safely(
    sdk: Any,
    *,
    enabled: bool,
    user_text: str,
    assistant_text: str,
    vault_id: str,
    session_id: str,
    source_msg_id: str,
    enable_background_ingest: bool,
    ingest_llm: Any | None,
) -> None:
    """Stage (and optionally ingest) without ever propagating a failure."""
    if not enabled or not user_text.strip():
        return

    def work() -> None:
        try:
            # Session-level exact dedupe prevents duplicate hot-buffer writes
            # when a host retries the same turn. This is a plain SDK read, not a
            # SQL rewrite, and it never blocks response bytes.
            if session_id and sdk.db.has_staging_duplicate(
                vault_id, session_id, user_text.strip()
            ):
                return
            sdk.stage(
                user_text,
                vault_id=vault_id,
                source_session=session_id,
                source_msg_id=source_msg_id,
            )
            if enable_background_ingest:
                sdk.ingest_turn(
                    user_text=user_text,
                    assistant_text=assistant_text,
                    vault_id=vault_id,
                    session_id=session_id or None,
                    source_msg_id=source_msg_id,
                    llm=ingest_llm,
                )
        except Exception as exc:
            logger.warning(
                "MemLocket background turn persistence failed open: %s: %s",
                type(exc).__name__,
                exc,
            )

    try:
        await asyncio.to_thread(work)
    except Exception as exc:
        logger.warning(
            "MemLocket background task failed open: %s: %s",
            type(exc).__name__,
            exc,
        )


# ---------------------------------------------------------------------------
async def _after_streamed_turn_safely(
    sdk: Any,
    assistant_parts: list[str],
    **kwargs: Any,
) -> None:
    """Run end-of-stream persistence with the fully accumulated assistant text."""
    await _after_turn_safely(
        sdk,
        assistant_text="".join(assistant_parts),
        **kwargs,
    )


# FastAPI application
# ---------------------------------------------------------------------------
def create_proxy_app(
    sdk: Any,
    upstream_openai_base: str,
    upstream_anthropic_base: str | None = None,
    pack_timeout_ms: int = 300,
    enable_background_ingest: bool = False,
    ingest_llm: Any | None = None,
    transport: httpx.AsyncBaseTransport | httpx.BaseTransport | None = None,
) -> FastAPI:
    """Create the dual-protocol local reverse proxy."""
    timeout_seconds = max(0.001, float(pack_timeout_ms) / 1000.0)
    anthropic_base = upstream_anthropic_base or upstream_openai_base

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.memlocket_http_client = httpx.AsyncClient(
            transport=transport,
            timeout=httpx.Timeout(60.0, read=300.0),
            follow_redirects=False,
        )
        try:
            yield
        finally:
            await app.state.memlocket_http_client.aclose()

    from memlocket import __version__
    app = FastAPI(title="MemLocket Proxy", version=__version__, lifespan=lifespan)

    async def handle(request: Request, kind: str, background_tasks: BackgroundTasks) -> Response:
        raw_body = await request.body()
        try:
            payload = json.loads(raw_body.decode("utf-8-sig"))
            if not isinstance(payload, dict):
                raise ValueError("request body must be a JSON object")
        except Exception as exc:
            return JSONResponse(
                {"error": {"message": f"Invalid JSON body: {exc}", "type": "invalid_request_error"}},
                status_code=400,
            )

        stream = payload.get("stream") is True
        incognito_header = _truthy(request.headers.get("x-memlocket-incognito"))
        vault_header = (request.headers.get("x-memlocket-vault") or "").strip() or None
        cwd_header = (request.headers.get("x-memlocket-cwd") or "").strip() or None
        session_id = (request.headers.get("x-memlocket-session") or "").strip()
        source_msg_id = (
            (request.headers.get("x-memlocket-message-id") or "").strip()
            or str(payload.get("id") or "")
        )

        user_text = extract_last_user_text(payload)
        prefilter = None
        prefilter_failed = False
        try:
            prefilter = prefilter_turn(user_text)
        except Exception as exc:
            prefilter_failed = True
            logger.warning("MemLocket prefilter failed open: %s: %s", type(exc).__name__, exc)

        is_incognito = incognito_header or bool(
            prefilter is not None and prefilter.action == "no_write"
        )
        status = "injected"
        modified_payload: dict[str, Any] | None = None
        vault_id = vault_header or "work"
        should_stage = bool(prefilter is not None and prefilter.action == "ingest")
        stream_capture = _StreamCapture()

        if is_incognito:
            status = "incognito"
            modified_payload = None
            should_stage = False
        elif prefilter_failed:
            status = "fail-open"
            modified_payload = None
            should_stage = False
        else:
            try:
                pack = await _pack_with_timeout(
                    sdk,
                    query=user_text,
                    vault_id=vault_header,
                    cwd=cwd_header,
                    session_id=session_id or None,
                    timeout_seconds=timeout_seconds,
                )
                vault_id = str(pack.report.vault or vault_header or "work")
                block = ensure_context_block(pack.rendered_context)
                modified_payload = _append_context(kind, payload, block)
            except Exception as exc:
                # Critical fail-open: forward the original request, never a
                # half-injected variant, and keep the upstream 200 answer.
                status = "fail-open"
                modified_payload = None
                should_stage = False
                logger.warning(
                    "MemLocket recall failed open; forwarding original request: %s: %s",
                    type(exc).__name__,
                    exc,
                )

        if modified_payload is None:
            outgoing_body = raw_body
        else:
            outgoing_body = json.dumps(
                modified_payload,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")

        upstream_url = _upstream_url(
            upstream_openai_base if kind == "openai" else anthropic_base,
            kind,
        )
        upstream_headers = _upstream_headers(request, stream)

        client = getattr(app.state, "memlocket_http_client", None)
        owns_client = client is None
        if client is None:
            client = httpx.AsyncClient(
                transport=transport,
                timeout=httpx.Timeout(60.0, read=300.0),
                follow_redirects=False,
            )
        try:
            if not stream:
                upstream = await client.post(
                    upstream_url,
                    headers=upstream_headers,
                    content=outgoing_body,
                )
                upstream_ok = 200 <= upstream.status_code < 300
                content_type = upstream.headers.get("content-type", "application/json")
                response = Response(
                    content=upstream.content,
                    status_code=upstream.status_code,
                    headers={
                        "content-type": content_type,
                        "X-MemLocket-Status": status,
                    },
                )
                if should_stage and not is_incognito and upstream_ok:
                    background_tasks.add_task(
                        _after_turn_safely,
                        sdk,
                        enabled=True,
                        user_text=user_text,
                        assistant_text=_extract_response_text(kind, upstream.content),
                        vault_id=vault_id,
                        session_id=session_id,
                        source_msg_id=source_msg_id,
                        enable_background_ingest=enable_background_ingest,
                        ingest_llm=ingest_llm,
                    )
                    response.background = background_tasks
                if owns_client:
                    await client.aclose()
                return response

            stream_stack = AsyncExitStack()
            try:
                upstream = await stream_stack.enter_async_context(
                    client.stream(
                        "POST",
                        upstream_url,
                        headers=upstream_headers,
                        content=outgoing_body,
                    )
                )
            except Exception:
                await stream_stack.aclose()
                raise
        except Exception as exc:
            if owns_client:
                await client.aclose()
            logger.warning("MemLocket upstream request failed: %s: %s", type(exc).__name__, exc)
            return JSONResponse(
                {"error": {"message": f"Upstream request failed: {exc}", "type": "upstream_error"}},
                status_code=502,
            )

        async def passthrough() -> AsyncIterator[bytes]:
            decoder = codecs.getincrementaldecoder("utf-8")("replace")
            sse_buffer = ""
            try:
                # aiter_bytes() gives decoded plaintext for gzip providers while
                # still preserving the exact decompressed bytes sent downstream.
                async for chunk in upstream.aiter_bytes():
                    try:
                        sse_buffer += decoder.decode(chunk)
                        sse_buffer = _consume_sse_lines(sse_buffer, stream_capture)
                    except Exception:
                        pass
                    yield chunk
                try:
                    sse_buffer += decoder.decode(b"", final=True)
                    if sse_buffer:
                        sse_buffer += "\n"
                        _consume_sse_lines(sse_buffer, stream_capture)
                except Exception:
                    pass
            finally:
                try:
                    await stream_stack.aclose()
                except Exception as exc:
                    logger.warning(
                        "MemLocket SSE stream close failed open: %s: %s",
                        type(exc).__name__,
                        exc,
                    )
                finally:
                    if owns_client:
                        await client.aclose()

        upstream_media_type = upstream.headers.get(
            "content-type", "text/event-stream"
        ).split(";", 1)[0].strip() or "text/event-stream"
        if should_stage and not is_incognito and 200 <= upstream.status_code < 300:
            background_tasks.add_task(
                _after_streamed_turn_safely,
                sdk,
                stream_capture.parts,
                enabled=True,
                user_text=user_text,
                vault_id=vault_id,
                session_id=session_id,
                source_msg_id=source_msg_id,
                enable_background_ingest=enable_background_ingest,
                ingest_llm=ingest_llm,
            )

        return StreamingResponse(
            passthrough(),
            status_code=upstream.status_code,
            media_type=upstream_media_type,
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "X-MemLocket-Status": status,
            },
            background=background_tasks,
        )

    @app.get("/health")
    def health() -> dict[str, Any]:
        vaults: Any = []
        try:
            vaults = sdk.db.list_vaults()
        except Exception:
            pass
        return {
            "status": "ok",
            "service": "memlocket-proxy",
            "vaults": vaults,
        }

    @app.get("/v1/models")
    async def list_models(request: Request) -> Response:
        from urllib.parse import urlsplit

        client = getattr(app.state, "memlocket_http_client", None)
        owns_client = client is None
        if client is None:
            client = httpx.AsyncClient(
                transport=transport,
                timeout=httpx.Timeout(60.0, read=300.0),
                follow_redirects=False,
            )
        try:
            root = upstream_openai_base.strip().rstrip("/")
            path = urlsplit(root).path.rstrip("/")
            if path.endswith("/models"):
                models_url = root
            elif path:
                models_url = root + "/models"
            else:
                models_url = root + "/v1/models"
            upstream = await client.get(models_url, headers=_upstream_headers(request, False))
            return Response(
                content=upstream.content,
                status_code=upstream.status_code,
                headers={
                    "content-type": upstream.headers.get("content-type", "application/json"),
                    "X-MemLocket-Status": "passthrough",
                },
            )
        except Exception as exc:
            return JSONResponse(
                {"error": {"message": f"Upstream request failed: {exc}", "type": "upstream_error"}},
                status_code=502,
            )
        finally:
            if owns_client:
                await client.aclose()

    @app.post("/v1/chat/completions")
    async def openai_chat_completions(request: Request, background_tasks: BackgroundTasks) -> Response:
        return await handle(request, "openai", background_tasks)

    @app.post("/v1/messages")
    async def anthropic_messages(request: Request, background_tasks: BackgroundTasks) -> Response:
        return await handle(request, "anthropic", background_tasks)

    # Useful for tests and embedding without reaching into closures.
    app.state.memlocket_proxy = {
        "sdk": sdk,
        "pack_timeout_ms": pack_timeout_ms,
        "enable_background_ingest": enable_background_ingest,
        "upstream_openai_base": upstream_openai_base,
        "upstream_anthropic_base": anthropic_base,
    }
    return app


__all__ = [
    "MEMLOCKET_CONTEXT_START",
    "MEMLOCKET_CONTEXT_END",
    "wrap_context_block",
    "CONTEXT_START",
    "CONTEXT_END",
    "create_proxy_app",
    "inject_openai_messages",
    "inject_anthropic_system",
    "ensure_context_block",
    "extract_last_user_text",
]
