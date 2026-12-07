"""Adversarial end-to-end regressions for the audit-hardening work packages."""

from __future__ import annotations

import gzip
import io
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient

from memlocket import MemLocket, MemoryStatus, PrivacyLevel
from memlocket.adapters.hooks_cli import handle_prompt_submit, handle_stop
from memlocket.adapters.mcp_server import MCPServer
from memlocket.adapters.proxy import _upstream_url, create_proxy_app, inject_openai_messages
from memlocket.adapters.rest import create_rest_app
from memlocket.core.ingest import gather_conflict_candidates
from memlocket.core.llm import LLMConfig, OpenAICompatLLM, extract_json_loose
from memlocket.core.vector import (
    EmbedderConfig,
    HashTestEmbedder,
    OpenAICompatEmbedder,
    build_embedder_from_env,
)
from memlocket.ui.inspector import render_inspector_html

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"


def _iso_offset(days: float = 0.0, hours: float = 0.0, minutes: float = 0.0) -> str:
    moment = datetime.now(timezone.utc) + timedelta(days=days, hours=hours, minutes=minutes)
    return moment.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _wait_until(predicate, timeout: float = 2.0) -> bool:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return bool(predicate())


class SequenceLLM:
    """Deterministic external LLM double; production code paths stay unchanged."""

    def __init__(self, payloads: list[dict[str, Any]]) -> None:
        self.payloads = list(payloads)
        self.calls = 0

    def chat_json(self, system_prompt: str, user_prompt: str, max_tokens: int | None = None):
        self.calls += 1
        return self.payloads.pop(0), {"provider": "sequence-test"}


class CaptureAssistantLLM:
    """Capture assistant_text from the real consolidation prompt."""

    def __init__(self) -> None:
        self.assistant_texts: list[str] = []
        self.user_texts: list[str] = []
        self.calls = 0

    def chat_json(self, system_prompt: str, user_prompt: str, max_tokens: int | None = None):
        self.calls += 1
        try:
            payload = json.loads(user_prompt)
        except Exception:
            payload = {}
        self.assistant_texts.append(str(payload.get("assistant_text") or ""))
        self.user_texts.append(str(payload.get("user_text") or ""))
        return {"operations": []}, {"provider": "capture-test"}


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *_: Any) -> None:
        return None

    def read(self) -> bytes:
        return self._body


def test_concurrent_six_threads_200_add_and_pack_each_without_exception(tmp_path: Path) -> None:
    """WP1.1: one shared connection must survive 6 x 200 add()+pack() calls."""
    with MemLocket(tmp_path / "concurrent.db") as ml:
        start = threading.Barrier(6)
        errors: list[str] = []

        def worker(worker_id: int) -> None:
            try:
                start.wait(timeout=10)
                for index in range(200):
                    ml.add(
                        f"worker-{worker_id} concurrent marker {index}",
                        vault_id="work",
                    )
                    ml.pack(
                        f"concurrent marker worker-{worker_id}",
                        vault_id="work",
                    )
            except BaseException as exc:  # capture every thread failure
                errors.append(f"{type(exc).__name__}: {exc}")

        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(worker, range(6)))

        assert errors == []
        assert len(ml.db.list_all_memories()) == 1200


def test_fts_and_vector_starvation_plus_supersede_latest(tmp_path: Path) -> None:
    """WP1.2: other-vault noise and 35 old versions cannot evict the live row."""
    embedder = HashTestEmbedder(dim=128)
    with MemLocket(tmp_path / "starvation.db", embedder=embedder) as ml:
        for index in range(35):
            ml.add(
                f"alpha migration checklist other-vault noise {index}",
                vault_id="work/other-project",
            )
        target = ml.add(
            "alpha migration checklist current project target",
            vault_id="work",
        )
        now_iso = _iso_offset()
        fts = ml.db.fts_search(
            "alpha migration checklist",
            limit=1,
            vault_ids=["work"],
            active_only=True,
            now_iso=now_iso,
        )
        assert fts and fts[0][0] == target.memory_id
        active_ids = ml.db.get_active_memory_ids(["work"], now_iso)
        vector = ml.vector_index.search(
            embedder.embed(["alpha migration checklist"])[0],
            top_k=1,
            allowed_ids=active_ids,
        )
        assert vector and vector[0][0] == target.memory_id
        pack = ml.pack("alpha migration checklist", vault_id="work")
        assert target.memory_id in {item.memory_id for item in pack.l1_items}
        candidates, _ = gather_conflict_candidates(
            ml,
            "alpha migration checklist",
            "work",
        )
        assert target.memory_id in {item.memory_id for item in candidates}

        old = ml.add(
            "orion rollout plan initial version",
            vault_id="work",
            memory_type="semantic",
        )
        latest = old
        for version in range(1, 36):
            latest = ml.supersede(
                latest.memory_id,
                f"orion rollout plan version {version}",
                confidence=0.95,
            )
        latest_now_iso = _iso_offset()
        fts_latest = ml.db.fts_search(
            "orion rollout plan",
            limit=1,
            vault_ids=["work"],
            active_only=True,
            now_iso=latest_now_iso,
        )
        assert fts_latest and fts_latest[0][0] == latest.memory_id
        latest_pack = ml.pack("orion rollout plan", vault_id="work")
        assert latest.memory_id in {item.memory_id for item in latest_pack.l1_items}
        latest_candidates, _ = gather_conflict_candidates(
            ml,
            "orion rollout plan",
            "work",
        )
        assert latest.memory_id in {item.memory_id for item in latest_candidates}

        retired = ml.add("retired crimson token", vault_id="work")
        ml.supersede(retired.memory_id, "current crimson token", confidence=0.95)
        retired_pack = ml.pack("retired crimson token", vault_id="work")
        assert any(
            trace.memory_id == retired.memory_id and trace.reason == "SUPERSEDED"
            for trace in retired_pack.report.excluded
        )


def test_update_privacy_gate_and_sensitive_staging_mixed(tmp_path: Path) -> None:
    """WP2.1: UPDATE cannot downgrade sensitive, upgrade sticks, staging is gated."""
    with MemLocket(tmp_path / "privacy_gate.db") as ml:
        normal = ml.add(
            "deployment policy baseline",
            vault_id="work",
            memory_type="procedural",
        )
        upgrade_payload = {
            "operations": [
                {
                    "action": "UPDATE",
                    "target_memory_id": normal.memory_id,
                    "content": "deployment policy now classified sensitive",
                    "memory_type": "procedural",
                    "privacy_level": "sensitive",
                    "confidence": 0.95,
                    "reason": "privacy_upgrade",
                }
            ]
        }
        upgraded = ml.ingest_turn(
            "update the deployment policy classification",
            vault_id="work",
            llm=SequenceLLM([upgrade_payload]),
        )
        assert upgraded.executed_count == 1
        upgraded_id = upgraded.operations[0].memory_id
        assert upgraded_id is not None
        upgraded_item = ml.db.get_memory(upgraded_id)
        assert upgraded_item is not None
        assert upgraded_item.privacy_level == PrivacyLevel.SENSITIVE

        downgrade_payload = {
            "operations": [
                {
                    "action": "UPDATE",
                    "target_memory_id": upgraded_id,
                    "content": "deployment policy attempted downgrade",
                    "memory_type": "procedural",
                    "privacy_level": "normal",
                    "confidence": 0.95,
                    "reason": "privacy_downgrade",
                }
            ]
        }
        downgraded = ml.ingest_turn(
            "update the deployment policy classification again",
            vault_id="work",
            llm=SequenceLLM([downgrade_payload]),
        )
        assert any(
            outcome.reason == "REJECTED_PRIVACY_DOWNGRADE"
            for outcome in downgraded.operations
        )
        assert ml.db.get_memory(upgraded_id).privacy_level == PrivacyLevel.SENSITIVE  # type: ignore[union-attr]
        try:
            ml.supersede(
                upgraded_id,
                "direct SDK downgrade attempt",
                confidence=0.95,
                privacy_level=PrivacyLevel.NORMAL,
            )
        except PermissionError:
            pass
        else:
            raise AssertionError("sensitive SDK downgrade was not rejected")

        staged = ml.add(
            "mixed sensitive staging secret",
            vault_id="life",
            privacy_level=PrivacyLevel.SENSITIVE,
            status=MemoryStatus.STAGING,
        )
        mixed = ml.pack(
            "mixed sensitive staging secret",
            vault_id="work",
            mixed_secondary="life",
        )
        assert staged.memory_id not in {item.memory_id for item in mixed.l0_items}
        assert any(
            trace.memory_id == staged.memory_id
            and trace.reason == "BLOCKED_BY_PRIVACY_GATE"
            for trace in mixed.report.excluded
        )
        audit: list[tuple[str, Any]] = []
        safe = ml.db.fetch_staging_hot_buffer(
            "life",
            _iso_offset(minutes=-5),
            allow_sensitive_vault=None,
            now_iso=_iso_offset(),
            audit_exclusions=audit,
        )
        assert staged.memory_id not in {item.memory_id for item in safe}
        assert any(
            item.memory_id == staged.memory_id and reason == "BLOCKED_BY_PRIVACY_GATE"
            for reason, item in audit
        )


def test_cross_process_vector_merge_and_dotted_db_path(tmp_path: Path) -> None:
    """WP1.3: two true OS processes must merge sidecars without lost writes."""
    db_path = tmp_path / "agent.v1.db"
    with MemLocket(db_path):
        pass

    go_path = tmp_path / "go.flag"
    outputs = [tmp_path / "a.json", tmp_path / "b.json"]
    readies = [tmp_path / "a.ready", tmp_path / "b.ready"]
    worker_code = "\n".join(
        [
            "import json, sys, time",
            "from pathlib import Path",
            f"sys.path.insert(0, {str(SRC_ROOT)!r})",
            "from memlocket import MemLocket",
            "from memlocket.core.vector import HashTestEmbedder",
            "db_path = Path(sys.argv[1])",
            "go_path = Path(sys.argv[2])",
            "out_path = Path(sys.argv[3])",
            "ready_path = Path(sys.argv[4])",
            "content = sys.argv[5]",
            "ready_path.write_text('ready', encoding='utf-8')",
            "deadline = time.time() + 15",
            "while not go_path.exists():",
            "    if time.time() > deadline:",
            "        raise SystemExit('barrier timeout')",
            "    time.sleep(0.005)",
            "with MemLocket(db_path, embedder=HashTestEmbedder(dim=64)) as ml:",
            "    item = ml.add(content, vault_id='work')",
            "    out_path.write_text(json.dumps({'id': item.memory_id}), encoding='utf-8')",
        ]
    )
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    processes = [
        subprocess.Popen(
            [sys.executable, "-c", worker_code, str(db_path), str(go_path), str(out), str(ready), content],
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for out, ready, content in zip(
            outputs,
            readies,
            ("process A vector memory", "process B vector memory"),
        )
    ]
    assert _wait_until(lambda: all(path.exists() for path in readies), timeout=10)
    go_path.write_text("go", encoding="utf-8")
    for process in processes:
        stdout, stderr = process.communicate(timeout=30)
        assert process.returncode == 0, f"stdout={stdout!r} stderr={stderr!r}"

    ids = {json.loads(path.read_text(encoding="utf-8"))["id"] for path in outputs}
    assert len(ids) == 2
    with MemLocket(db_path, embedder=HashTestEmbedder(dim=64)) as ml:
        assert ml.vector_index is not None
        assert ids.issubset(ml.vector_index.ids())
        assert len(ml.db.list_all_memories()) == 2
    assert Path(f"{db_path}.vec.npy").is_file()
    assert Path(f"{db_path}.ids.json").is_file()


def test_ttl_inheritance_and_future_valid_from_gate(tmp_path: Path) -> None:
    """WP2.2/WP2.3: TTL never becomes permanent and future rows stay invisible."""
    with MemLocket(tmp_path / "time_gate.db") as ml:
        original = ml.add(
            "temporary incident status",
            vault_id="work",
            memory_type="episodic",
            ttl_hours=24,
        )
        inherited = ml.supersede(
            original.memory_id,
            "temporary incident status refreshed",
            confidence=0.95,
        )
        assert inherited.ttl_expires_at == original.ttl_expires_at
        renewed = ml.supersede(
            inherited.memory_id,
            "temporary incident status renewed",
            confidence=0.95,
            ttl_hours=48,
        )
        assert renewed.ttl_expires_at is not None
        assert renewed.ttl_expires_at != original.ttl_expires_at

        future_iso = _iso_offset(days=30)
        future = ml.add(
            "future roadmap marker",
            vault_id="work",
            created_at=future_iso,
            last_validated_at=future_iso,
        )
        future_pack = ml.pack("future roadmap marker", vault_id="work")
        assert future.memory_id not in {item.memory_id for item in future_pack.l1_items}
        assert any(
            trace.memory_id == future.memory_id and trace.reason == "NOT_YET_VALID"
            for trace in future_pack.report.excluded
        )
        future_pin = ml.add(
            "future pinned marker",
            vault_id="work",
            is_pinned=True,
            created_at=future_iso,
            last_validated_at=future_iso,
        )
        pinned = ml.db.fetch_l0_pinned(["work"], "work", now_iso=_iso_offset())
        assert future_pin.memory_id not in {item.memory_id for item in pinned}


def test_proxy_gzip_sse_url_paths_developer_role_and_http_500_no_stage(tmp_path: Path) -> None:
    """WP4.1: decompressed SSE passthrough, URL join, 2xx-only ingestion."""
    sse = (
        b'data: {"choices":[{"delta":{"content":"Hello "}}]}\n\n'
        b'data: {"choices":[{"delta":{"content":"gzip world"}}]}\n\n'
        b'data: [DONE]\n\n'
    )
    captured: dict[str, Any] = {}
    llm = CaptureAssistantLLM()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            captured["models_url"] = str(request.url)
            return httpx.Response(200, json={"object": "list", "data": [{"id": "mock"}]})
        captured["accept_encoding"] = request.headers.get("accept-encoding")
        captured["url"] = str(request.url)
        captured["request_json"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream", "content-encoding": "gzip"},
            content=gzip.compress(sse),
        )

    with MemLocket(tmp_path / "proxy.db") as sdk:
        app = create_proxy_app(
            sdk,
            "https://upstream.invalid",
            "https://anthropic.invalid",
            enable_background_ingest=True,
            ingest_llm=llm,
            transport=httpx.MockTransport(handler),
        )
        with TestClient(app) as client:
            with client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": "mock",
                    "stream": True,
                    "messages": [
                        {"role": "developer", "content": "developer policy"},
                        {"role": "user", "content": "remember gzip stream marker"},
                    ],
                },
            ) as response:
                body = b"".join(response.iter_bytes())
            assert response.status_code == 200
            body_text = body.decode("utf-8")
            assert "Hello " in body_text and "gzip world" in body_text
            models = client.get("/v1/models")
            assert models.status_code == 200
            assert models.json()["data"][0]["id"] == "mock"
        assert captured["accept_encoding"] == "identity"
        assert captured["url"] == "https://upstream.invalid/v1/chat/completions"
        assert captured["models_url"] == "https://upstream.invalid/v1/models"
        sent_messages = captured["request_json"]["messages"]
        assert sum(message.get("role") == "developer" for message in sent_messages) == 1
        assert sum(message.get("role") == "system" for message in sent_messages) == 0
        assert "MEMLOCKET_CONTEXT_START" in sent_messages[0]["content"]
        assert _wait_until(lambda: "Hello gzip world" in llm.assistant_texts, timeout=3)

    assert _upstream_url("https://host", "openai") == "https://host/v1/chat/completions"
    assert _upstream_url("https://host/api/v3", "openai") == "https://host/api/v3/chat/completions"
    assert (
        _upstream_url("https://host/v1beta/openai", "openai")
        == "https://host/v1beta/openai/chat/completions"
    )

    with MemLocket(tmp_path / "proxy_500.db") as sdk:
        def failing_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(500, json={"error": "upstream failure"})

        app = create_proxy_app(
            sdk,
            "https://upstream.invalid",
            enable_background_ingest=True,
            transport=httpx.MockTransport(failing_handler),
        )
        with TestClient(app) as client:
            response = client.post(
                "/v1/chat/completions",
                json={"model": "mock", "messages": [{"role": "user", "content": "normal user turn"}]},
            )
        assert response.status_code == 500
        time.sleep(0.25)
        assert sdk.db.list_all_memories() == []


def test_hooks_mcp_rest_and_inspector_hardening(tmp_path: Path, monkeypatch) -> None:
    """WP4.2-4.4: route fidelity, transcript fallback, errors, and UI state."""
    hook_db = tmp_path / "hooks.db"
    mixed = handle_prompt_submit(
        hook_db,
        "python 报错 咖啡 外卖",
        stage_hot=False,
    )
    assert mixed["report"]["is_mixed"] is True
    assert mixed["report"]["route_source"] == "keyword_rule"
    assert mixed["vault"] == "work"

    transcript = tmp_path / "transcript.jsonl"
    transcript.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "user",
                        "message": {
                            "role": "user",
                            "content": [{"type": "text", "text": "transcript user marker"}],
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "assistant",
                        "message": {
                            "role": "assistant",
                            "content": [{"type": "text", "text": "transcript assistant marker"}],
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("MEMLOCKET_LLM_API_KEY", raising=False)
    monkeypatch.setenv("MEMLOCKET_ENABLE_LLM", "1")
    capture = CaptureAssistantLLM()
    stopped = handle_stop(
        hook_db,
        "",
        "",
        transcript_path=transcript,
        llm=capture,
    )
    assert stopped["action"] == "ingest"
    assert capture.assistant_texts[-1] == "transcript assistant marker"

    with MemLocket(tmp_path / "mcp.db") as sdk:
        sdk.create_vault("work/project-a")
        server = MCPServer(sdk, default_vault="work")
        before = {row["vault_id"] for row in sdk.db.list_vaults()}
        missing = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "resources/read",
                "params": {"uri": "memory://l0/no-such-vault"},
            }
        )
        after = {row["vault_id"] for row in sdk.db.list_vaults()}
        assert missing is not None and missing["error"]["code"] == -32602
        assert before == after
        listed = server.handle_message(
            {"jsonrpc": "2.0", "id": 2, "method": "resources/list", "params": {}}
        )
        assert listed is not None
        uris = {resource["uri"] for resource in listed["result"]["resources"]}
        assert "memory://l0/work/project-a" in uris
        templates = server.handle_message(
            {"jsonrpc": "2.0", "id": 3, "method": "resources/templates/list", "params": {}}
        )
        assert templates is not None
        assert templates["result"]["resourceTemplates"][0]["uriTemplate"] == "memory://l0/{vault}"

        remembered = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "memory_remember", "arguments": {"content": "validate this rule"}},
            }
        )
        assert remembered is not None
        memory_id = json.loads(remembered["result"]["content"][0]["text"])["memory_id"]
        validated = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "memory_validate", "arguments": {"memory_id": memory_id}},
            }
        )
        assert validated is not None
        assert json.loads(validated["result"]["content"][0]["text"])["validated"] is True

    with MemLocket(tmp_path / "rest.db") as sdk:
        sdk.add("rest audit marker", vault_id="work")
        client = TestClient(create_rest_app(sdk))
        assert client.post("/v1/pack", json={"query": "x", "l0_budget": "NaN?"}).status_code == 400
        assert client.post(
            "/v1/memories", json={"content": "x", "confidence": "not-a-number"}
        ).status_code == 400
        assert client.get("/v1/reviews?days=not-an-int").status_code == 400
        pack_response = client.post("/v1/pack", json={"query": "rest audit marker"})
        assert pack_response.status_code == 200
        audit_brief = client.get("/v1/audit").json()
        assert audit_brief
        assert "report_json" not in audit_brief[0] and "report" not in audit_brief[0]
        audit_full = client.get("/v1/audit?include_payload=true").json()
        assert "report_json" in audit_full[0] and "report" in audit_full[0]
        cors = client.get("/health", headers={"Origin": "http://localhost:4321"})
        assert cors.headers.get("access-control-allow-origin") == "http://localhost:4321"
        evil = client.get("/health", headers={"Origin": "https://evil.example"})
        assert evil.headers.get("access-control-allow-origin") is None
        client.close()

    html = render_inspector_html()
    assert "oldPinned=!!old.is_pinned" in html
    assert "Pinned Redline (old)" in html
    assert 'id="api-base"' in html
    assert "http://127.0.0.1:8766" in html
    assert "https://cdn." not in html


def test_router_entity_and_json_extraction_boundaries(tmp_path: Path) -> None:
    """WP2.4: ASCII word boundaries, CJK matching, custom keywords, loose JSON."""
    with MemLocket(tmp_path / "router_entity.db") as ml:
        therapist = ml.router.route("therapist notes")
        assert therapist.source == "fallback"
        api_route = ml.router.route("rapid api integration")
        assert api_route.source == "keyword_rule"
        assert api_route.primary_vault == "work"

        ml.register_entity("Go", vault_id="work", aliases=["go"])
        assert ml.db.find_matching_entity_ids("good morning", ["work"]) == []
        assert ml.db.find_matching_entity_ids("please use Go today", ["work"])
        cjk = ml.register_entity("Alpine", vault_id="work", aliases=["雪山"])
        assert ml.db.find_matching_entity_ids("周末去雪山徒步", ["work"]) == [cjk.entity_id]

        custom = ml.router.__class__(
            ml.db,
            work_keywords=["quantum"],
            life_keywords=["baking"],
        )
        custom_route = custom.route("quantum baking")
        assert custom_route.is_mixed is True
        assert custom_route.source == "keyword_rule"

    payload = extract_json_loose(
        'Note {foo} -> {"operations": [{"action": "ADD"}]}'
    )
    assert payload == {"operations": [{"action": "ADD"}]}
    # Object-first scanning intentionally finds the balanced inner object before
    # falling back to top-level arrays.
    assert extract_json_loose('prefix [{"action": "ADD"}] suffix') == {"action": "ADD"}
    assert extract_json_loose('prefix [1, 2] suffix') == [1, 2]


def test_import_overwrite_preserves_links_merge_caps_and_audit_prune(tmp_path: Path) -> None:
    """WP2.3/WP3: overwrite is in-place, MERGE bounds metadata, audit stays capped."""
    with MemLocket(tmp_path / "governance.db") as ml:
        left = ml.add("left import marker", vault_id="work")
        right = ml.add("right import marker", vault_id="work")
        ml.link(left.memory_id, right.memory_id, relation_type="related_to", strength=0.9)
        exported = json.loads(ml.export_json())
        for row in exported["memories"]:
            if row["memory_id"] == left.memory_id:
                row["content"] = "left import marker overwritten"
        ml.import_json(json.dumps(exported), merge_strategy="overwrite")
        assert ml.db.get_1hop_neighbors([left.memory_id])
        assert ml.db.get_memory(left.memory_id).content == "left import marker overwritten"  # type: ignore[union-attr]

        target = ml.add(
            "merge target deployment rule",
            vault_id="work",
            memory_type="procedural",
            raw_excerpt="original excerpt",
            source_msg_id="msg-original",
        )
        for index in range(22):
            payload = {
                "operations": [
                    {
                        "action": "MERGE",
                        "target_memory_id": target.memory_id,
                        "content": f"merge target deployment detail {index}",
                        "memory_type": "procedural",
                        "confidence": 0.95,
                        "reason": "bounded_merge",
                    }
                ]
            }
            result = ml.ingest_turn(
                f"merge deployment detail {index}",
                vault_id="work",
                source_msg_id=f"msg-{index}",
                llm=SequenceLLM([payload]),
            )
            assert result.status == "success"
        merged = ml.db.get_memory(target.memory_id)
        assert merged is not None
        assert len(merged.raw_excerpt) <= 4000
        assert merged.raw_excerpt.count("\n---\n") <= 9
        source_ids = merged.source_msg_id.splitlines()
        assert len(source_ids) <= 20
        assert len(source_ids) == len(set(source_ids))
        assert "msg-21" in source_ids

        for index in range(25):
            ml.db.write_audit_log(
                "prune_probe",
                "work",
                {"index": index},
            )
        deleted = ml.db.prune_audit_logs(keep_days=3650, max_rows=5)
        assert deleted >= 20
        assert len(ml.db.list_audit_logs(limit=1000)) <= 5


def test_openai_compat_embedder_env_and_endpoint(tmp_path: Path, monkeypatch) -> None:
    """WP1.4: explicit opt-in, batching, first-call dim inference, custom roots."""
    calls: list[tuple[str, dict[str, Any], str | None]] = []

    def fake_urlopen(request, timeout=None):
        payload = json.loads(request.data.decode("utf-8"))
        calls.append((request.full_url, payload, request.headers.get("Authorization")))
        data = [
            {"index": index, "embedding": [1.0, 2.0, 3.0, 4.0]}
            for index in range(len(payload["input"]))
        ]
        return _FakeHTTPResponse({"data": data})

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    import memlocket as memlocket_package
    assert memlocket_package.OpenAICompatEmbedder is OpenAICompatEmbedder
    embedder = OpenAICompatEmbedder(
        model="embed-model",
        api_key="embed-key",
        base_url="https://embed.example/api/v3",
        batch_size=2,
    )
    matrix = embedder.embed(["a", "b", "c"])
    assert matrix.shape == (3, 4)
    assert embedder.dim == 4
    assert len(calls) == 2
    assert calls[0][0] == "https://embed.example/api/v3/embeddings"
    assert calls[0][1]["model"] == "embed-model"
    assert calls[0][2] == "Bearer embed-key"

    cfg = EmbedderConfig.from_env(
        {
            "MEMLOCKET_EMBED_API_KEY": "preferred",
            "OPENAI_API_KEY": "fallback",
            "MEMLOCKET_EMBED_BASE_URL": "https://preferred/v1",
            "OPENAI_BASE_URL": "https://fallback/v1",
            "MEMLOCKET_EMBED_MODEL": "preferred-model",
            "MEMLOCKET_EMBED_DIM": "4",
        }
    )
    assert cfg.api_key == "preferred"
    assert cfg.base_url == "https://preferred/v1"
    assert cfg.model == "preferred-model"
    assert cfg.dim == 4
    assert build_embedder_from_env({"OPENAI_API_KEY": "only-key"}) is None

    db_path = tmp_path / "auto_dim.db"
    with MemLocket(db_path, embedder=embedder) as ml:
        item = ml.add("auto dimension vector memory", vault_id="work")
        assert ml.vector_index is not None
        assert ml.vector_index.dim == 4
        assert item.memory_id in ml.vector_index.ids()
    reopened_embedder = OpenAICompatEmbedder(
        model="embed-model",
        api_key="embed-key",
        base_url="https://embed.example/api/v3",
    )
    with MemLocket(db_path, embedder=reopened_embedder) as ml:
        assert ml.vector_index is not None
        assert ml.vector_index.dim == 4
        assert item.memory_id in ml.vector_index.ids()


def test_llm_env_priority_and_transient_retry(monkeypatch) -> None:
    """WP2.4: unified env precedence, all-start JSON scan, 2 retries, empty choices guard."""
    cfg = LLMConfig.from_env(
        {
            "MEMLOCKET_LLM_API_KEY": "preferred",
            "DEEPSEEK_API_KEY": "deepseek",
            "OPENAI_API_KEY": "openai",
            "MEMLOCKET_LLM_BASE_URL": "https://preferred/v1",
            "DEEPSEEK_BASE_URL": "https://deepseek/v1",
            "OPENAI_BASE_URL": "https://openai/v1",
            "MEMLOCKET_LLM_MODEL": "preferred-model",
            "MEMLOCKET_LLM_TIMEOUT": "7.5",
            "MEMLOCKET_LLM_MAX_TOKENS": "1234",
        }
    )
    assert cfg.api_key == "preferred"
    assert cfg.base_url == "https://preferred/v1"
    assert cfg.model == "preferred-model"
    assert cfg.timeout_sec == 7.5
    assert cfg.max_tokens == 1234
    openai_only = LLMConfig.from_env({"OPENAI_API_KEY": "openai"})
    assert openai_only.model == "gpt-4o-mini"
    assert openai_only.base_url == "https://api.openai.com/v1"

    attempts = {"count": 0}

    def flaky_urlopen(request, timeout=None):
        attempts["count"] += 1
        if attempts["count"] <= 2:
            raise urllib.error.HTTPError(
                request.full_url,
                503,
                "temporary",
                {},
                io.BytesIO(b'{"error":"temporary"}'),
            )
        return _FakeHTTPResponse(
            {
                "model": "mock-model",
                "choices": [
                    {
                        "message": {"content": '{"action":"ADD","confidence":0.9}'},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"total_tokens": 3},
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", flaky_urlopen)
    monkeypatch.setattr("memlocket.core.llm.time.sleep", lambda _seconds: None)
    llm = OpenAICompatLLM(
        LLMConfig(api_key="key", base_url="https://mock/v1", model="mock-model")
    )
    parsed, meta = llm.chat_json("system", "user")
    assert parsed == {"action": "ADD", "confidence": 0.9}
    assert meta["finish_reason"] == "stop"
    assert attempts["count"] == 3

