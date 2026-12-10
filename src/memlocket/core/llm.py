"""Zero-dependency OpenAI-compatible LLM client with defensive retries."""

from __future__ import annotations

import http.client
import json
import os
import random
import re
import ssl
import time
import uuid
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_TRANSIENT_HTTP_CODES = {429, 500, 502, 503, 504}


def _balanced_span(text: str, start: int, open_ch: str, close_ch: str) -> str | None:
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == open_ch:
            depth += 1
        elif char == close_ch:
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None


def extract_json_loose(raw_text: str) -> Any:
    """Extract valid JSON from prose, trying every balanced object/array start."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty LLM response; expected JSON")

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    fence = _FENCE_RE.search(text)
    if fence:
        try:
            return json.loads(fence.group(1).strip())
        except json.JSONDecodeError:
            pass

    # Objects win over arrays regardless of textual position. This prevents a
    # prose marker such as "Step [1]:" from masking the later operations object.
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        position = 0
        while position < len(text):
            start = text.find(open_ch, position)
            if start < 0:
                break
            candidate = _balanced_span(text, start, open_ch, close_ch)
            if candidate is not None:
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    pass
            position = start + 1

    raise ValueError(f"Failed to parse JSON from LLM output: {text[:240]!r}")


@dataclass
class LLMConfig:
    api_key: str
    base_url: str = "https://api.deepseek.com/v1"
    model: str = "deepseek-v4.1-flash"
    timeout_sec: float = 30.0
    max_tokens: int = 2048
    temperature: float = 0.1

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "LLMConfig":
        source = os.environ if env is None else env

        def _float(name: str, default: float) -> float:
            try:
                return float(source.get(name) or default)
            except (TypeError, ValueError):
                return default

        def _int(name: str, default: int) -> int:
            try:
                return int(source.get(name) or default)
            except (TypeError, ValueError):
                return default

        api_key = (
            source.get("MEMLOCKET_LLM_API_KEY")
            or source.get("DEEPSEEK_API_KEY")
            or source.get("OPENAI_API_KEY")
            or ""
        )
        explicit_base = (
            source.get("MEMLOCKET_LLM_BASE_URL")
            or source.get("DEEPSEEK_BASE_URL")
            or source.get("OPENAI_BASE_URL")
        )
        only_openai = bool(source.get("OPENAI_API_KEY")) and not (
            source.get("MEMLOCKET_LLM_API_KEY") or source.get("DEEPSEEK_API_KEY")
        )
        default_base = "https://api.openai.com/v1" if only_openai else "https://api.deepseek.com/v1"
        default_model = "gpt-4o-mini" if only_openai else "deepseek-v4.1-flash"
        model = (source.get("MEMLOCKET_LLM_MODEL") or default_model).strip()
        return cls(
            api_key=api_key,
            base_url=(explicit_base or default_base).rstrip("/"),
            model=model,
            timeout_sec=max(0.1, _float("MEMLOCKET_LLM_TIMEOUT", 30.0)),
            max_tokens=max(1, _int("MEMLOCKET_LLM_MAX_TOKENS", 2048)),
        )


class OpenAICompatLLM:
    """Minimal stdlib OpenAI-compatible chat client for consolidation tasks."""

    def __init__(self, config: LLMConfig | None = None) -> None:
        self.config = config or LLMConfig.from_env()
        self.extra_headers: dict[str, str] = {}
        raw_headers = os.environ.get("MEMLOCKET_LLM_HEADERS_JSON", "").strip()
        if raw_headers:
            try:
                parsed_headers = json.loads(raw_headers)
                if isinstance(parsed_headers, dict):
                    self.extra_headers = {str(k): str(v) for k, v in parsed_headers.items()}
            except (TypeError, ValueError, json.JSONDecodeError):
                self.extra_headers = {}
        self.extra_headers.setdefault("User-Agent", "MemLocket/0.2.3")
        if "opencode.ai" in self.config.base_url.lower() and "x-opencode-session" not in self.extra_headers:
            self.extra_headers["x-opencode-session"] = (
                os.environ.get("MEMLOCKET_LLM_SESSION_ID") or f"memlocket-{uuid.uuid4().hex[:16]}"
            )

    def with_session(self, session_id: str) -> "OpenAICompatLLM":
        clone = OpenAICompatLLM(self.config)
        clone.extra_headers = dict(self.extra_headers)
        clone.extra_headers["x-opencode-session"] = str(session_id)
        return clone

    def _request_once(self, request: urllib.request.Request) -> dict[str, Any]:
        with urllib.request.urlopen(request, timeout=self.config.timeout_sec) as response:
            decoded = response.read().decode("utf-8")
        value = json.loads(decoded)
        if not isinstance(value, dict):
            raise RuntimeError("LLM response must be a JSON object")
        return value

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int | None = None,
        _length_retry: int = 0,
    ) -> tuple[Any, dict[str, Any]]:
        """Invoke chat completions with up to four transient-error retries."""
        if not self.config.api_key:
            raise RuntimeError(
                "Missing API key: set MEMLOCKET_LLM_API_KEY, DEEPSEEK_API_KEY, or OPENAI_API_KEY"
            )

        url = f"{self.config.base_url}/chat/completions"
        payload = {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "max_tokens": max_tokens or self.config.max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.config.api_key}",
                **self.extra_headers,
            },
            method="POST",
        )

        raw: dict[str, Any] | None = None
        last_error: Exception | None = None
        max_transient_retries = 4
        for attempt in range(max_transient_retries + 1):
            try:
                raw = self._request_once(request)
                break
            except urllib.error.HTTPError as exc:
                last_error = exc
                if exc.code not in _TRANSIENT_HTTP_CODES or attempt >= max_transient_retries:
                    detail = ""
                    try:
                        detail = exc.read().decode("utf-8", errors="replace")[:300]
                    except Exception:
                        pass
                    raise RuntimeError(f"LLM HTTP {exc.code}: {detail}") from exc
                try:
                    exc.close()
                except Exception:
                    pass
            except (
                urllib.error.URLError,
                TimeoutError,
                ssl.SSLError,
                http.client.RemoteDisconnected,
                http.client.HTTPException,
                ConnectionResetError,
                OSError,
            ) as exc:
                last_error = exc
                if attempt >= max_transient_retries:
                    raise RuntimeError(f"LLM request failed: {exc}") from exc
            time.sleep(min(4.0, 0.5 * (2**attempt)) + random.uniform(0.0, 0.15))

        if raw is None:
            raise RuntimeError(f"LLM request failed: {last_error}")

        choices = raw.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise RuntimeError("LLM response contains no choices")
        choice = choices[0]
        message = choice.get("message", {})
        content = message.get("content") if isinstance(message, dict) else ""
        finish_reason = choice.get("finish_reason")
        effective_max = int(max_tokens or self.config.max_tokens)

        def _retry_for_length() -> tuple[Any, dict[str, Any]] | None:
            if finish_reason == "length" and _length_retry < 2 and effective_max < 32768:
                return self.chat_json(
                    system_prompt,
                    user_prompt,
                    max_tokens=min(effective_max * 2, 32768),
                    _length_retry=_length_retry + 1,
                )
            return None

        if not content and finish_reason == "length":
            retried = _retry_for_length()
            if retried is not None:
                return retried
            raise RuntimeError(
                "LLM content empty with finish_reason='length' (reasoning budget exhausted); increase max_tokens"
            )
        if isinstance(content, (dict, list)):
            parsed = content
        else:
            try:
                parsed = extract_json_loose(str(content or ""))
            except ValueError:
                retried = _retry_for_length()
                if retried is not None:
                    return retried
                raise
        meta = {
            "model": raw.get("model", self.config.model),
            "finish_reason": finish_reason,
            "usage": raw.get("usage", {}),
        }
        return parsed, meta

