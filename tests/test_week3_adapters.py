"""Week 3 adversarial acceptance tests: adapters + offline inspector."""
from __future__ import annotations

import io
import json
import sys
import sqlite3
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from memlocket import MemLocket
from memlocket import cli
from memlocket.adapters.hooks_cli import (
    handle_prompt_submit,
    handle_session_start,
    handle_stop,
    parse_hook_payload,
    run_hook_safe,
)
from memlocket.adapters.mcp_server import MCPServer
from memlocket.adapters.proxy import (
    CONTEXT_END,
    CONTEXT_START,
    create_proxy_app,
    extract_last_user_text,
    inject_anthropic_system,
    inject_openai_messages,
)
from memlocket.adapters.rest import create_rest_app
from memlocket.ui.inspector import render_inspector_html


class MockLLM:
    """Deterministic offline LLM implementing the core chat_json protocol."""

    def __init__(self, content: str = "用户偏好先给结论再解释"):
        self.content = content
        self.calls = 0

    def chat_json(self, system_prompt: str, user_prompt: str, max_tokens: int | None = None):
        self.calls += 1
        return (
            {
                "operations": [
                    {
                        "action": "ADD",
                        "content": self.content,
                        "memory_type": "semantic",
                        "privacy_level": "normal",
                        "confidence": 0.95,
                        "entities": [],
                        "links": [],
                        "reason": "offline test plan",
                    }
                ]
            },
            {"provider": "mock", "call": self.calls},
        )


class AssistantCaptureLLM:
    """Offline test double that records assistant_text from ingest prompts."""

    def __init__(self):
        self.calls = 0
        self.assistant_texts: list[str] = []
        self.user_prompts: list[str] = []

    def chat_json(self, system_prompt: str, user_prompt: str, max_tokens: int | None = None):
        self.calls += 1
        self.user_prompts.append(user_prompt)
        try:
            prompt_payload = json.loads(user_prompt)
        except Exception:
            prompt_payload = {}
        self.assistant_texts.append(str(prompt_payload.get("assistant_text") or ""))
        return ({"operations": []}, {"provider": "capture"})


def _wait_until(predicate, timeout: float = 1.0) -> bool:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return bool(predicate())


class SSEStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]):
        self.chunks = chunks

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk


def _staging_count(db_path: str | Path) -> int:
    with MemLocket(db_path) as sdk:
        return sum(item.status.value == "staging" for item in sdk.db.list_all_memories())


def _tool_payload(response: dict[str, Any]) -> Any:
    result = response["result"]
    assert result["isError"] is False, result
    return json.loads(result["content"][0]["text"])


def _mcp_ndjson(server: MCPServer, messages: list[dict[str, Any]], malformed: str = "") -> list[dict[str, Any]]:
    text = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in messages)
    if malformed:
        text += malformed + "\n"
    in_stream = io.StringIO(text)
    out_stream = io.StringIO()
    server.serve_stdio(in_stream, out_stream)
    return [json.loads(line) for line in out_stream.getvalue().splitlines() if line.strip()]


def test_mcp_server_stdio_full_protocol(tmp_path: Path):
    db = tmp_path / "mcp.db"
    with MemLocket(db) as sdk:
        sdk.create_vault("work/mcp", parent_vault="work")
        sdk.add(
            "MCP_OLD_CONFLICT_RULE 旧规则",
            vault_id="work/mcp",
            is_pinned=False,
        )
        old = sdk.add("MCP_OLD_CONFLICT_RULE 旧规则", vault_id="work/mcp")
        conflict = sdk.supersede(
            old.memory_id,
            "MCP_NEW_CONFLICT_RULE 新规则",
            confidence=0.70,
        )
        assert conflict.status.value == "conflict_pending"
        sensitive = sdk.add(
            "MCP_SENSITIVE_SECRET_DO_NOT_LEAK",
            vault_id="work/mcp",
            privacy_level="sensitive",
        )
        sensitive_old = sdk.add(
            "MCP_SENSITIVE_CONFLICT_OLD_DO_NOT_LEAK",
            vault_id="work/mcp",
            privacy_level="sensitive",
            is_pinned=True,
        )
        sensitive_conflict = sdk.supersede(
            sensitive_old.memory_id,
            "MCP_SENSITIVE_CONFLICT_NEW_DO_NOT_LEAK",
            confidence=0.90,
        )
        assert sensitive_conflict.status.value == "conflict_pending"
        assert sensitive_conflict.privacy_level.value == "sensitive"
        forget_me = sdk.add(
            "MCP_FORGET_MARKER 清理目标",
            vault_id="work/mcp",
        )

        server = MCPServer(sdk, default_vault="work")
        messages: list[dict[str, Any]] = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            {"jsonrpc": "2.0", "id": 3, "method": "resources/list", "params": {}},
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {
                    "name": "memory_switch_vault",
                    "arguments": {
                        "vault_id": "work/mcp",
                        "create_if_missing": True,
                    },
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {
                    "name": "memory_remember",
                    "arguments": {
                        "content": "MCP_REMEMBER_MARKER 用户偏好简洁回答",
                        "is_pinned": True,
                        "memory_type": "semantic",
                    },
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {
                    "name": "memory_recall",
                    "arguments": {"query": "MCP_REMEMBER_MARKER"},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 13,
                "method": "tools/call",
                "params": {
                    "name": "memory_inspect",
                    "arguments": {"view": "recent", "vault_id": "work/mcp"},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 14,
                "method": "tools/call",
                "params": {
                    "name": "memory_resolve_conflict",
                    "arguments": {
                        "conflict_id": conflict.memory_id,
                        "decision": "keep_both",
                    },
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 15,
                "method": "tools/call",
                "params": {
                    "name": "memory_forget",
                    "arguments": {"memory_id": forget_me.memory_id},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 16,
                "method": "resources/read",
                "params": {"uri": "memory://l0/work"},
            },
            {
                "jsonrpc": "2.0",
                "id": 17,
                "method": "resources/read",
                "params": {"uri": "memory://conflicts"},
            },
            {
                "jsonrpc": "2.0",
                "id": 18,
                "method": "tools/call",
                "params": {"name": "not_a_tool", "arguments": {}},
            },
            {"jsonrpc": "2.0", "id": 19, "method": "ping", "params": {}},
        ]
        responses = _mcp_ndjson(server, messages, malformed="{bad json")
        by_id = {response.get("id"): response for response in responses if response.get("id") is not None}
        parse_errors = [response for response in responses if "error" in response and response.get("id") is None]
        assert parse_errors and parse_errors[-1]["error"]["code"] == -32700

        from memlocket import __version__ as memlocket_version

        assert by_id[1]["result"]["protocolVersion"] == "2024-11-05"
        assert by_id[1]["result"]["serverInfo"] == {"name": "memlocket", "version": memlocket_version}
        tool_names = [tool["name"] for tool in by_id[2]["result"]["tools"]]
        assert len(tool_names) == 8
        assert tool_names == [
            "memory_recall",
            "memory_remember",
            "memory_forget",
            "memory_resolve_conflict",
            "memory_switch_vault",
            "memory_inspect",
            "memory_validate",
            "memory_reinforce",
        ]
        resource_uris = [item["uri"] for item in by_id[3]["result"]["resources"]]
        assert "memory://l0/work" in resource_uris
        assert "memory://conflicts" in resource_uris

        assert json.loads(by_id[10]["result"]["content"][0]["text"])["active_vault"] == "work/mcp"
        remembered = _tool_payload(by_id[11])
        assert remembered["content"].startswith("MCP_REMEMBER_MARKER")
        recall = _tool_payload(by_id[12])
        assert recall["report"]["vault"] == "work/mcp"
        assert "selected" in recall["report"] and "excluded" in recall["report"]
        inspect_text = by_id[13]["result"]["content"][0]["text"]
        assert "MCP_SENSITIVE_SECRET_DO_NOT_LEAK" not in inspect_text
        assert "MCP_SENSITIVE_CONFLICT_NEW_DO_NOT_LEAK" not in inspect_text
        resolved = _tool_payload(by_id[14])
        assert resolved["decision"] == "keep_both"
        assert _tool_payload(by_id[15])["deleted"] is True
        assert sdk.db.get_memory(forget_me.memory_id) is None
        assert forget_me.memory_id not in [mid for mid, _score in sdk.db.fts_search("MCP_FORGET_MARKER", limit=10)]
        assert by_id[16]["result"]["contents"][0]["uri"] == "memory://l0/work"
        assert "contents" in by_id[17]["result"]
        conflict_resource_text = by_id[17]["result"]["contents"][0]["text"]
        conflict_resource = json.loads(conflict_resource_text)
        assert isinstance(conflict_resource, list)
        assert "MCP_SENSITIVE_CONFLICT_OLD_DO_NOT_LEAK" not in conflict_resource_text
        assert "MCP_SENSITIVE_CONFLICT_NEW_DO_NOT_LEAK" not in conflict_resource_text
        assert all(
            str(item.get("privacy_level") or "").lower() != "sensitive"
            for item in conflict_resource
            if isinstance(item, dict)
        )
        assert by_id[18]["result"]["isError"] is True
        assert by_id[19]["result"] == {}

        # Content-Length framing must work for both input and output.
        framed_message = {"jsonrpc": "2.0", "id": 77, "method": "initialize", "params": {}}
        body = json.dumps(framed_message, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        framed_input = b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body
        framed_output = io.BytesIO()
        server.serve_stdio(io.BytesIO(framed_input), framed_output)
        header, payload = framed_output.getvalue().split(b"\r\n\r\n", 1)
        assert header.startswith(b"Content-Length: ")
        assert int(header.split(b":", 1)[1].strip()) == len(payload)
        assert json.loads(payload)["result"]["serverInfo"]["name"] == "memlocket"


def test_hooks_cli_lifecycle_and_fail_open(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".memlocket-vault").write_text("work/lab\n", encoding="utf-8")
    db = tmp_path / "hooks.db"

    with MemLocket(db) as sdk:
        sdk.create_vault("work/lab", parent_vault="work")
        sdk.add(
            "SESSION_L0_RULE 始终先给结论",
            vault_id="work/lab",
            is_pinned=True,
        )

    started = json.loads(handle_session_start(db, cwd=str(repo), output_format="json"))
    assert started["vault"] == "work/lab"
    assert started["route_source"] == "dir_binding"
    assert "SESSION_L0_RULE" in started["rendered_context"]
    assert started["pending_conflicts_count"] == 0
    assert "report" in started

    normal = handle_prompt_submit(
        db,
        "我们继续讨论 SQLite 的架构优化",
        cwd=str(repo),
        session_id="hook-session-1",
    )
    assert normal["action"] == "ingest"
    assert normal["vault"] == "work/lab"
    assert normal["injected_context"]
    assert "report" in normal
    before_no_write = _staging_count(db)

    no_write = handle_prompt_submit(
        db,
        "别记这件事：这是临时隐私内容",
        cwd=str(repo),
        session_id="hook-session-1",
    )
    assert no_write["action"] == "no_write"
    assert no_write["injected_context"] == ""
    assert _staging_count(db) == before_no_write

    before_stop = _staging_count(db)
    stopped = handle_stop(
        db,
        "离线模式也要保存这条热缓冲",
        cwd=str(repo),
        session_id="hook-session-stop",
    )
    assert stopped["action"] == "stage"
    assert stopped["staged"] is True
    assert _staging_count(db) == before_stop + 1

    mock_llm = MockLLM("用户偏好先用一个表格再解释")
    merged = handle_stop(
        db,
        "记录一个长期偏好：用户喜欢离线工具",
        assistant_text="已记录",
        cwd=str(repo),
        session_id="hook-session-llm",
        enable_llm=True,
        llm=mock_llm,
    )
    assert merged["action"] == "ingest"
    assert merged["result"]["status"] in {"success", "partial"}
    assert merged["result"]["executed_count"] >= 1
    assert mock_llm.calls >= 1

    # Callable form of the safe wrapper must also succeed.
    rc, output, error = run_hook_safe(
        handle_session_start,
        db_path=db,
        cwd=str(repo),
        output_format="json",
    )
    assert rc == 0 and not error
    assert json.loads(output)["vault"] == "work/lab"

    broken_db = tmp_path / "not-sqlite.db"
    broken_db.write_text("this is not a sqlite database", encoding="utf-8")
    for action in ("session-start", "prompt-submit", "stop"):
        rc, _, stderr = run_hook_safe(
            action,
            db_path=broken_db,
            stdin_text=json.dumps({"prompt": "故障注入测试", "cwd": str(repo)}),
        )
        assert rc == 0
        assert stderr
        assert "fail-open" in stderr

    rc, _, stderr = run_hook_safe("prompt-submit", db_path=db, stdin_text="{bad json")
    assert rc == 0
    assert stderr
    assert parse_hook_payload('{"prompt": "ok", "cwd": "."}')["prompt"] == "ok"


def test_proxy_openai_nonstream_and_sse_streaming_and_dedup(tmp_path: Path):
    db = tmp_path / "proxy-openai.db"
    sdk = MemLocket(db)
    sdk.add(
        "OPENAI_PINNED_MARKER 用户指定必须遵守的规则",
        vault_id="work",
        is_pinned=True,
    )

    seen_requests: list[httpx.Request] = []
    sse_chunks = [
        b'data: {"id":"chunk-1","choices":[{"delta":{"content":"hello"}}]}\n\n',
        b'data: {"id":"chunk-2","choices":[{"delta":{"content":" world"}}]}\n\n',
        b"data: [DONE]\n\n",
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        body = json.loads(request.content.decode("utf-8"))
        if body.get("stream") is True:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=SSEStream(sse_chunks),
            )
        return httpx.Response(
            200,
            json={"id": "upstream-ok", "choices": [{"message": {"content": "upstream answer"}}]},
        )

    app = create_proxy_app(
        sdk,
        "https://upstream.invalid/v1",
        pack_timeout_ms=2000,
        transport=httpx.MockTransport(handler),
    )
    client = TestClient(app)
    old_block = f"{CONTEXT_START}\n旧内容必须被替换\n{CONTEXT_END}"
    original_user = "请根据 OPENAI_PINNED_MARKER 回答"
    request_payload = {
        "model": "test-model",
        "messages": [
            {"role": "system", "content": f"既有系统提示\n\n{old_block}"},
            {"role": "user", "content": original_user},
        ],
    }
    response = client.post(
        "/v1/chat/completions",
        json=request_payload,
        headers={
            "X-MemLocket-Vault": "work",
            "X-MemLocket-Session": "openai-session-1",
        },
    )
    assert response.status_code == 200
    assert response.headers["x-memlocket-status"] == "injected"
    assert response.json()["choices"][0]["message"]["content"] == "upstream answer"

    upstream_payload = json.loads(seen_requests[-1].content.decode("utf-8"))
    upstream_system = upstream_payload["messages"][0]["content"]
    assert upstream_system.count(CONTEXT_START) == 1
    assert upstream_system.count(CONTEXT_END) == 1
    assert "旧内容必须被替换" not in upstream_system
    assert "OPENAI_PINNED_MARKER" in upstream_system
    assert upstream_payload["messages"][-1]["content"] == original_user

    before_stream = _staging_count(db)
    stream_payload = {
        "model": "test-model",
        "stream": True,
        "messages": [{"role": "user", "content": "流式 SSE 必须逐块透传"}],
    }
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json=stream_payload,
        headers={
            "X-MemLocket-Vault": "work",
            "X-MemLocket-Session": "openai-stream-session",
        },
    ) as stream_response:
        assert stream_response.status_code == 200
        assert stream_response.headers["x-memlocket-status"] == "injected"
        raw = b"".join(stream_response.iter_raw())
    assert b"chunk-1" in raw
    assert b"chunk-2" in raw
    assert raw.endswith(b"data: [DONE]\n\n")
    assert _staging_count(db) == before_stream + 1

    before_incognito = _staging_count(db)
    incognito = client.post(
        "/v1/chat/completions",
        json={"model": "test-model", "messages": [{"role": "user", "content": "临时私密问题"}]},
        headers={
            "X-MemLocket-Vault": "work",
            "X-MemLocket-Incognito": "true",
        },
    )
    assert incognito.status_code == 200
    assert incognito.headers["x-memlocket-status"] == "incognito"
    assert _staging_count(db) == before_incognito

    natural_incognito = client.post(
        "/v1/chat/completions",
        json={"model": "test-model", "messages": [{"role": "user", "content": "别记这件事：只回答，不要存储"}]},
        headers={"X-MemLocket-Vault": "work"},
    )
    assert natural_incognito.headers["x-memlocket-status"] == "incognito"
    assert _staging_count(db) == before_incognito

    # Pure helper safety: user's final message text remains byte-for-byte intact.
    helper_messages = [{"role": "user", "content": original_user}]
    injected = inject_openai_messages(helper_messages, "ONLY_ONE_NEW_BLOCK")
    assert injected[-1]["content"] == original_user
    assert injected[0]["role"] == "system"
    assert injected[0]["content"].count(CONTEXT_START) == 1
    assert extract_last_user_text({"messages": helper_messages}) == original_user
    client.close()
    sdk.close()


def test_proxy_anthropic_messages_and_fail_open(tmp_path: Path):
    db = tmp_path / "proxy-anthropic.db"
    sdk = MemLocket(db)
    sdk.add(
        "ANTHROPIC_PINNED_MARKER 必须透明注入",
        vault_id="work",
        is_pinned=True,
    )

    seen_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        body = json.loads(request.content.decode("utf-8"))
        if body.get("stream") is True:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=SSEStream([
                    b'event: message_start\ndata: {"type":"message_start"}\n\n',
                    b'event: content_block_delta\ndata: {"type":"content_block_delta","delta":{"text":"ok"}}\n\n',
                    b"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
                ]),
            )
        return httpx.Response(
            200,
            json={"id": "msg_mock", "type": "message", "content": [{"type": "text", "text": "anthropic-answer"}]},
        )

    app = create_proxy_app(
        sdk,
        "https://openai.invalid/v1",
        upstream_anthropic_base="https://anthropic.invalid/v1",
        pack_timeout_ms=2000,
        transport=httpx.MockTransport(handler),
    )
    client = TestClient(app)
    old_block = f"{CONTEXT_START}\n旧 Anthropic 内容\n{CONTEXT_END}"

    string_system_response = client.post(
        "/v1/messages",
        json={
            "model": "claude-test",
            "system": f"保留这条系统规则\n\n{old_block}",
            "messages": [{"role": "user", "content": "ANTHROPIC_PINNED_MARKER 测试"}],
        },
        headers={
            "X-MemLocket-Vault": "work",
            "anthropic-version": "2023-06-01",
        },
    )
    assert string_system_response.status_code == 200
    assert string_system_response.headers["x-memlocket-status"] == "injected"
    upstream = json.loads(seen_requests[-1].content.decode("utf-8"))
    system_text = upstream["system"]
    assert isinstance(system_text, str)
    assert system_text.count(CONTEXT_START) == 1
    assert "保留这条系统规则" in system_text
    assert "旧 Anthropic 内容" not in system_text
    assert "ANTHROPIC_PINNED_MARKER" in system_text

    with client.stream(
            "POST",
            "/v1/messages",
            json={
                "model": "claude-test",
                "stream": True,
                "system": [
                    {"type": "text", "text": "列表系统规则"},
                    {"type": "text", "text": old_block},
                ],
                "messages": [{"role": "user", "content": "流式 Anthropic 请求"}],
            },
            headers={"X-MemLocket-Vault": "work"},
        ) as list_system_response:
            assert list_system_response.status_code == 200
            assert list_system_response.headers["x-memlocket-status"] == "injected"
            raw = b"".join(list_system_response.iter_raw())
    
    assert b"content_block_delta" in raw and b"message_stop" in raw
    upstream = json.loads(seen_requests[-1].content.decode("utf-8"))
    system_parts = upstream["system"]
    serialized_system = json.dumps(system_parts, ensure_ascii=False)
    assert serialized_system.count(CONTEXT_START) == 1
    assert serialized_system.count(CONTEXT_END) == 1
    assert "列表系统规则" in serialized_system
    assert "旧 Anthropic 内容" not in serialized_system
    assert upstream["messages"][-1]["content"] == "流式 Anthropic 请求"
    assert inject_anthropic_system(None, "") is None

    stage_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    original_stage = sdk.stage

    def spy_stage(*args, **kwargs):
        stage_calls.append((args, kwargs))
        return original_stage(*args, **kwargs)

    sdk.stage = spy_stage
    original_pack = sdk.pack

    def raising_pack(*args, **kwargs):
        raise RuntimeError("simulated db failure")

    sdk.pack = raising_pack
    fail_open = client.post(
        "/v1/chat/completions",
        json={"model": "test-model", "messages": [{"role": "user", "content": "故障时仍要回答 SQLite 架构"}]},
        headers={"X-MemLocket-Vault": "work", "X-MemLocket-Session": "fail-open-no-stage"},
    )
    assert fail_open.status_code == 200
    assert fail_open.headers["x-memlocket-status"] == "fail-open"
    assert fail_open.json()["content"][0]["text"] == "anthropic-answer"
    fail_body = json.loads(seen_requests[-1].content.decode("utf-8"))
    assert CONTEXT_START not in json.dumps(fail_body, ensure_ascii=False)
    assert stage_calls == []

    sdk.pack = original_pack
    slow_app = create_proxy_app(
        sdk,
        "https://openai.invalid/v1",
        upstream_anthropic_base="https://anthropic.invalid/v1",
        pack_timeout_ms=20,
        transport=httpx.MockTransport(handler),
    )
    slow_client = TestClient(slow_app)

    def slow_pack(*args, **kwargs):
        time.sleep(0.08)
        return None

    sdk.pack = slow_pack
    started = time.perf_counter()
    timed_out = slow_client.post(
        "/v1/messages",
        json={
            "model": "claude-test",
            "messages": [{"role": "user", "content": "慢查询超时也不能阻塞"}],
        },
        headers={"X-MemLocket-Vault": "work", "X-MemLocket-Session": "timeout-no-stage"},
    )
    elapsed = time.perf_counter() - started
    assert timed_out.status_code == 200
    assert timed_out.headers["x-memlocket-status"] == "fail-open"
    assert timed_out.json()["content"][0]["text"] == "anthropic-answer"
    assert elapsed < 1.5
    assert stage_calls == []
    sdk.stage = original_stage
    sdk.pack = original_pack
    slow_client.close()
    client.close()
    sdk.close()


def test_proxy_streaming_background_ingest_receives_assistant_text(tmp_path: Path):
    db = tmp_path / "proxy-stream-ingest.db"
    sdk = MemLocket(db)
    capture_llm = AssistantCaptureLLM()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/messages"):
            chunks = [
                b'event: content_block_delta\ndata: {"type":"content_block_delta","delta":{"text":"anthropic-',
                b'part-1"}}\n\n',
                b'event: content_block_delta\ndata: {"type":"content_block_delta","delta":{"text":" anthropic-part-2"}}\n\n',
                b'event: message_stop\ndata: {"type":"message_stop"}\n\n',
            ]
        else:
            chunks = [
                b'data: {"choices":[{"delta":{"content":"openai-',
                b'part-1"}}]}\n\n',
                b'data: {"choices":[{"delta":{"content":" openai-part-2"}}]}\n\n',
                b"data: [DONE]\n\n",
            ]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=SSEStream(chunks),
        )

    app = create_proxy_app(
        sdk,
        "https://openai-stream.invalid/v1",
        upstream_anthropic_base="https://anthropic-stream.invalid/v1",
        pack_timeout_ms=2000,
        enable_background_ingest=True,
        ingest_llm=capture_llm,
        transport=httpx.MockTransport(handler),
    )
    client = TestClient(app)

    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": "stream-model",
            "stream": True,
            "messages": [{"role": "user", "content": "capture OpenAI streamed answer"}],
        },
        headers={
            "X-MemLocket-Vault": "work",
            "X-MemLocket-Session": "openai-stream-ingest-session",
        },
    ) as response:
        assert response.status_code == 200
        openai_raw = b"".join(response.iter_raw())
    assert b"openai-part-2" in openai_raw

    with client.stream(
        "POST",
        "/v1/messages",
        json={
            "model": "stream-model",
            "stream": True,
            "messages": [{"role": "user", "content": "capture Anthropic streamed answer"}],
        },
        headers={
            "X-MemLocket-Vault": "work",
            "X-MemLocket-Session": "anthropic-stream-ingest-session",
        },
    ) as response:
        assert response.status_code == 200
        anthropic_raw = b"".join(response.iter_raw())
    assert b"anthropic-part-2" in anthropic_raw

    assert _wait_until(lambda: len(capture_llm.assistant_texts) >= 2, timeout=2.0)
    assert "openai-part-1 openai-part-2" in capture_llm.assistant_texts
    assert "anthropic-part-1 anthropic-part-2" in capture_llm.assistant_texts
    assert capture_llm.calls >= 2
    client.close()
    sdk.close()


def test_rest_api_and_offline_inspector_ui(tmp_path: Path):
    db = tmp_path / "rest.db"
    with MemLocket(db) as sdk:
        sdk.create_vault("work/api", parent_vault="work")
        normal = sdk.add("NORMAL_REST_CONTENT", vault_id="work/api")
        sensitive = sdk.add(
            "SENSITIVE_REST_CONTENT_SHOULD_NOT_LEAK",
            vault_id="work/api",
            privacy_level="sensitive",
        )
        stale = sdk.add(
            "STALE_PROCEDURAL_REST",
            vault_id="work/api",
            memory_type="procedural",
            last_validated_at="2020-01-01T00:00:00.000Z",
        )
        pinned_old = sdk.add(
            "PINNED_OLD_REST",
            vault_id="work/api",
            is_pinned=True,
        )
        conflict = sdk.supersede(
            pinned_old.memory_id,
            "PINNED_NEW_REST",
            confidence=0.90,
        )
        assert conflict.status.value == "conflict_pending"

        app = create_rest_app(sdk, llm=MockLLM("REST_INGEST_RESULT"))
        client = TestClient(app)

        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["service"] == "memlocket-rest"

        vaults = client.get("/v1/vaults")
        assert vaults.status_code == 200
        assert any(row["vault_id"] == "work/api" for row in vaults.json())

        created_vault = client.post(
            "/v1/vaults",
            json={"vault_id": "work/api/child", "parent_vault": "work/api"},
        )
        assert created_vault.status_code == 200

        packed = client.post(
            "/v1/pack",
            json={"query": "NORMAL_REST_CONTENT", "vault_id": "work/api"},
        )
        assert packed.status_code == 200
        assert "report" in packed.json()
        assert "selected" in packed.json()["report"]
        assert "excluded" in packed.json()["report"]

        created = client.post(
            "/v1/memories",
            json={
                "content": "REST_CREATED_MEMORY",
                "vault_id": "work/api",
                "memory_type": "semantic",
            },
        )
        assert created.status_code == 200
        created_id = created.json()["memory_id"]

        staged = client.post(
            "/v1/memories/stage",
            json={
                "content": "REST_STAGED_MEMORY",
                "vault_id": "work/api",
                "session_id": "rest-stage-session",
            },
        )
        assert staged.status_code == 200
        assert staged.json()["status"] == "staging"

        ingested = client.post(
            "/v1/ingest",
            json={
                "user_text": "用户偏好 REST 离线调用",
                "assistant_text": "好的",
                "vault_id": "work/api",
                "session_id": "rest-ingest-session",
            },
        )
        assert ingested.status_code == 200
        assert ingested.json()["status"] in {"success", "partial"}

        conflicts = client.get("/v1/conflicts")
        assert conflicts.status_code == 200
        assert any(row["conflict_id"] == conflict.memory_id for row in conflicts.json())

        forbidden = client.post(
            f"/v1/conflicts/{conflict.memory_id}/resolve",
            json={"decision": "keep_new", "force_pinned": False},
        )
        assert forbidden.status_code == 403
        missing = client.post(
            "/v1/conflicts/UNKNOWN_CONFLICT/resolve",
            json={"decision": "keep_new"},
        )
        assert missing.status_code == 404
        bad_decision = client.post(
            f"/v1/conflicts/{conflict.memory_id}/resolve",
            json={"decision": "maybe"},
        )
        assert bad_decision.status_code == 400
        forced = client.post(
            f"/v1/conflicts/{conflict.memory_id}/resolve",
            json={"decision": "keep_new", "force_pinned": True},
        )
        assert forced.status_code == 200

        changes_default = client.get("/v1/changes")
        assert changes_default.status_code == 200
        assert sensitive.content not in changes_default.text
        changes_sensitive = client.get("/v1/changes?include_sensitive=true")
        assert changes_sensitive.status_code == 200
        assert sensitive.content in changes_sensitive.text

        reviews = client.get("/v1/reviews?review_days=90")
        assert reviews.status_code == 200
        assert any(row["memory_id"] == stale.memory_id for row in reviews.json())
        validated = client.post(f"/v1/reviews/{stale.memory_id}/validate")
        assert validated.status_code == 200
        assert validated.json()["validated"] is True

        audit = client.get("/v1/audit?limit=25")
        assert audit.status_code == 200
        assert isinstance(audit.json(), list)

        export_default = client.get("/v1/export/json")
        assert export_default.status_code == 200
        assert sensitive.content not in export_default.text
        export_sensitive = client.get("/v1/export/json?include_sensitive=true")
        assert export_sensitive.status_code == 200
        assert sensitive.content in export_sensitive.text
        markdown_default = client.get("/v1/export/markdown")
        assert markdown_default.status_code == 200
        assert sensitive.content not in markdown_default.text

        imported = client.post(
            "/v1/import/json",
            json={
                "json": export_sensitive.text,
                "merge_strategy": "skip_existing",
            },
        )
        assert imported.status_code == 200
        assert "memories" in imported.json()

        deleted = client.delete(f"/v1/memories/{created_id}")
        assert deleted.status_code == 200
        assert deleted.json()["deleted"] is True
        assert client.delete(f"/v1/memories/{created_id}").status_code == 404

        inspector = client.get("/inspector")
        assert inspector.status_code == 200
        html = inspector.text
        for marker in (
            "id=\"view-conflicts\"",
            "id=\"view-changes\"",
            "id=\"view-reviews\"",
            "id=\"view-pack\"",
            "force-pinned",
            "Keep New",
            "Keep Old",
            "Keep Both",
            "Forget",
            "Validate",
            "selected",
            "excluded",
        ):
            assert marker in html
        # The standalone inspector may point at the local REST origin, but it
        # must never load external CDN assets.
        assert "https://cdn." not in html
        assert "http://127.0.0.1:8766" in html
        assert "id=\"api-base\"" in html
        assert "Pinned Redline (old)" in html
        assert "<script" in html and "<style" in html
        assert render_inspector_html() == html

        client.close()


def test_cli_subcommands_end_to_end(tmp_path: Path, capsys, monkeypatch):
    db = tmp_path / "cli.db"
    exported = tmp_path / "cli-export.json"

    assert cli.main([
        "add",
        "--db",
        str(db),
        "--content",
        "CLI_E2E_MARKER 中文内容",
        "--vault",
        "work",
    ]) == 0
    add_output = capsys.readouterr().out
    added = json.loads(add_output)
    memory_id = added["memory_id"]
    assert added["content"] == "CLI_E2E_MARKER 中文内容"

    assert cli.main([
        "pack",
        "--db",
        str(db),
        "--query",
        "CLI_E2E_MARKER",
        "--context-only",
    ]) == 0
    pack_output = capsys.readouterr().out
    assert "CLI_E2E_MARKER" in pack_output

    assert cli.main([
        "export",
        "--db",
        str(db),
        "--format",
        "json",
        "--out",
        str(exported),
    ]) == 0
    capsys.readouterr()
    assert exported.exists()
    assert "CLI_E2E_MARKER" in exported.read_text(encoding="utf-8")

    assert cli.main(["forget", "--db", str(db), "--memory-id", memory_id]) == 0
    forget_output = json.loads(capsys.readouterr().out)
    assert forget_output["deleted"] is True

    (tmp_path / ".memlocket-vault").write_text("work\n", encoding="utf-8")
    assert cli.main([
        "hook",
        "session-start",
        "--db",
        str(db),
        "--cwd",
        str(tmp_path),
        "--format",
        "json",
    ]) == 0
    hook_output = json.loads(capsys.readouterr().out)
    assert hook_output["vault"] == "work"
    assert hook_output["route_source"] == "dir_binding"

    class BlockingBuffer:
        def read(self):
            time.sleep(5)
            return b""

    class BlockingStdin:
        def __init__(self):
            self.buffer = BlockingBuffer()

        def isatty(self):
            return False

    blocked_stdout = io.StringIO()
    monkeypatch.setattr(sys, "stdout", blocked_stdout)
    monkeypatch.setattr(sys, "stdin", BlockingStdin())
    started = time.perf_counter()
    rc = cli.main([
        "hook",
        "session-start",
        "--db",
        str(db),
        "--cwd",
        str(tmp_path),
        "--format",
        "json",
    ])
    elapsed = time.perf_counter() - started
    assert rc == 0
    assert elapsed < 0.5
    blocked_payload = json.loads(blocked_stdout.getvalue())
    assert blocked_payload["vault"] == "work"


def test_multi_agent_concurrent_shared_sqlite(tmp_path: Path):
    db = tmp_path / "shared-concurrent.db"
    # Create schema/default vaults once before parallel access.
    MemLocket(db).close()

    mcp_sdk = MemLocket(db)
    mcp_server = MCPServer(mcp_sdk, default_vault="work")

    rest_sdk = MemLocket(db)
    rest_app = create_rest_app(rest_sdk, llm=MockLLM("CONCURRENT_REST_INGEST"), mount_inspector=False)
    rest_client = TestClient(rest_app)
    proxy_requests: list[httpx.Request] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        proxy_requests.append(request)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "proxy-ok"}}]},
        )

    proxy_app = create_proxy_app(
        rest_sdk,
        "https://upstream.invalid/v1",
        pack_timeout_ms=3000,
        transport=httpx.MockTransport(upstream),
    )
    proxy_client = TestClient(proxy_app)

    errors: list[str] = []
    start_barrier = threading.Barrier(3)

    def mcp_worker() -> None:
        start_barrier.wait(timeout=10)
        for index in range(10):
            response = mcp_server.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 1000 + index,
                    "method": "tools/call",
                    "params": {
                        "name": "memory_remember",
                        "arguments": {
                            "content": f"MCP_CONCURRENT_{index:02d} shared SQLite note",
                            "vault_id": "work",
                            "mode": "direct",
                        },
                    },
                }
            )
            if not response or response["result"]["isError"]:
                raise AssertionError(response)

    def hook_worker() -> None:
        start_barrier.wait(timeout=10)
        for index in range(10):
            result = handle_prompt_submit(
                db,
                f"HOOK_CONCURRENT_{index:02d} shared SQLite hot note",
                vault_id="work",
                session_id=f"hook-concurrent-{index}",
                stage_hot=True,
            )
            if result["action"] != "ingest":
                raise AssertionError(result)

    def rest_proxy_worker() -> None:
        start_barrier.wait(timeout=10)
        for index in range(10):
            if index % 2 == 0:
                rest_response = rest_client.post(
                    "/v1/memories",
                    json={
                        "content": f"REST_CONCURRENT_{index:02d} shared SQLite direct note",
                        "vault_id": "work",
                    },
                )
                if rest_response.status_code != 200:
                    raise AssertionError(rest_response.text)
            else:
                proxy_response = proxy_client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "concurrent-model",
                        "messages": [
                            {
                                "role": "user",
                                "content": f"PROXY_CONCURRENT_{index:02d} shared SQLite event",
                            }
                        ],
                    },
                    headers={
                        "X-MemLocket-Vault": "work",
                        "X-MemLocket-Session": f"proxy-concurrent-{index}",
                    },
                )
                if proxy_response.status_code != 200:
                    raise AssertionError(proxy_response.text)
                if proxy_response.headers.get("x-memlocket-status") != "injected":
                    raise AssertionError(proxy_response.headers.get("x-memlocket-status"))

    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [
            pool.submit(mcp_worker),
            pool.submit(hook_worker),
            pool.submit(rest_proxy_worker),
        ]
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {exc}")

    assert errors == []
    assert not any("database is locked" in error for error in errors)

    verifier = MemLocket(db)
    try:
        items = verifier.db.list_all_memories()

        def count_prefix(prefix: str) -> int:
            return sum(item.content.startswith(prefix) for item in items)

        assert count_prefix("MCP_CONCURRENT_") == 10
        assert count_prefix("HOOK_CONCURRENT_") == 10
        assert count_prefix("REST_CONCURRENT_") == 5
        assert count_prefix("PROXY_CONCURRENT_") == 5
        assert sum(
            count_prefix(prefix)
            for prefix in (
                "MCP_CONCURRENT_",
                "HOOK_CONCURRENT_",
                "REST_CONCURRENT_",
                "PROXY_CONCURRENT_",
            )
        ) == 30

        mcp_pack = verifier.pack(
            "MCP_CONCURRENT_09",
            vault_id="work",
            total_budget=4000,
        )
        assert "MCP_CONCURRENT_09" in mcp_pack.rendered_context

        hook_read = handle_prompt_submit(
            db,
            "MCP_CONCURRENT_09",
            vault_id="work",
            session_id="verify-hook-read",
            stage_hot=False,
        )
        assert "MCP_CONCURRENT_09" in hook_read["injected_context"]

        verify_seen: list[httpx.Request] = []

        def verify_upstream(request: httpx.Request) -> httpx.Response:
            verify_seen.append(request)
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "verify-ok"}}]},
            )

        verify_proxy_sdk = MemLocket(db)
        verify_proxy = create_proxy_app(
            verify_proxy_sdk,
            "https://upstream.invalid/v1",
            pack_timeout_ms=3000,
            transport=httpx.MockTransport(verify_upstream),
        )
        verify_client = TestClient(verify_proxy)
        proxy_read = verify_client.post(
            "/v1/chat/completions",
            json={
                "model": "verify-model",
                "messages": [{"role": "user", "content": "please recall MCP_CONCURRENT_09"}],
            },
            headers={
                "X-MemLocket-Vault": "work",
                "X-MemLocket-Session": "verify-proxy-read",
            },
        )
        assert proxy_read.status_code == 200
        forwarded = json.loads(verify_seen[-1].content.decode("utf-8"))
        assert "MCP_CONCURRENT_09" in json.dumps(forwarded, ensure_ascii=False)
        verify_client.close()
        verify_proxy_sdk.close()

        with sqlite3.connect(db) as conn:
            assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            assert conn.execute(
                "SELECT COUNT(*) FROM memories WHERE content LIKE 'MCP_CONCURRENT_%'"
            ).fetchone()[0] == 10
            assert conn.execute(
                "SELECT COUNT(*) FROM memories WHERE content LIKE 'HOOK_CONCURRENT_%'"
            ).fetchone()[0] == 10
            assert conn.execute(
                "SELECT COUNT(*) FROM memories WHERE content LIKE 'REST_CONCURRENT_%'"
            ).fetchone()[0] == 5
            assert conn.execute(
                "SELECT COUNT(*) FROM memories WHERE content LIKE 'PROXY_CONCURRENT_%'"
            ).fetchone()[0] == 5
    finally:
        verifier.close()
        rest_client.close()
        proxy_client.close()
        rest_sdk.close()
        mcp_sdk.close()
