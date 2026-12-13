"""WP0 + WP7 real adversarial regressions for the v0.2 evolution engine."""

from __future__ import annotations

import json
import math
import os
import sqlite3
import time
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from memlocket import MemLocket
from memlocket.adapters.mcp_server import MCPServer
from memlocket.adapters.rest import create_rest_app
from memlocket import cli
from memlocket.core.db import SCHEMA_VERSION
from memlocket.core.ingest import prefilter_turn
from memlocket.core.llm import extract_json_loose
from memlocket.core.models import (
    MemoryItem,
    MemoryStatus,
    PrivacyLevel,
    compute_effective_mention_ema,
    parse_iso_utc,
)
from memlocket.core.retriever import compute_decay
from memlocket.ui.inspector import render_inspector_html

PROJECT_ROOT = Path(__file__).resolve().parents[1]
UTC = timezone.utc


class PlanLLM:
    """Deterministic transport stub; all consolidation decisions stay real."""

    def __init__(self, plan: dict[str, Any]) -> None:
        self.plan = plan
        self.calls = 0

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        self.calls += 1
        return self.plan, {"mock_transport": True, "call": self.calls}


def _utc_iso(value: datetime) -> str:
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _cooccur_edges(sdk: MemLocket) -> list[dict[str, Any]]:
    return [
        link
        for link in sdk.db.list_all_links()
        if link["relation_type"] == "co_occurs"
    ]


# ---------------------------------------------------------------------------
# Group 1: WP0 seven closing regressions
# ---------------------------------------------------------------------------


def test_wp0_seven_residual_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with MemLocket(tmp_path / "wp0.db") as sdk:
        pinned_normal = sdk.add(
            "Pinned normal policy: keep this statement",
            vault_id="work",
            is_pinned=True,
        )
        sensitive_merge_plan = PlanLLM(
            {
                "operations": [
                    {
                        "action": "MERGE",
                        "target_memory_id": pinned_normal.memory_id,
                        "content": "Sensitive challenger must persist as sensitive",
                        "privacy_level": "sensitive",
                        "confidence": 0.95,
                    }
                ]
            }
        )
        first = sdk.ingest_turn(
            "Merge a sensitive challenger into the pinned policy",
            vault_id="work",
            llm=sensitive_merge_plan,
        )
        assert first.downgraded_count == 1
        conflict_id = first.operations[0].memory_id
        assert conflict_id and conflict_id != pinned_normal.memory_id
        conflict = sdk.db.get_memory(conflict_id)
        original = sdk.db.get_memory(pinned_normal.memory_id)
        assert conflict is not None and original is not None
        assert conflict.status == MemoryStatus.CONFLICT_PENDING
        assert conflict.privacy_level == PrivacyLevel.SENSITIVE
        assert original.content == pinned_normal.content
        assert original.status == MemoryStatus.ACTIVE

        pinned_sensitive = sdk.add(
            "Pinned sensitive redline",
            vault_id="work",
            privacy_level="sensitive",
            is_pinned=True,
        )
        downgrade_plan = PlanLLM(
            {
                "operations": [
                    {
                        "action": "MERGE",
                        "target_memory_id": pinned_sensitive.memory_id,
                        "content": "Attempted normal replacement",
                        "privacy_level": "normal",
                        "confidence": 0.99,
                    }
                ]
            }
        )
        second = sdk.ingest_turn(
            "Try to downgrade the pinned sensitive redline",
            vault_id="work",
            llm=downgrade_plan,
        )
        assert second.rejected_count == 1
        assert second.operations[0].reason == "REJECTED_PRIVACY_DOWNGRADE"
        assert sdk.db.get_memory(pinned_sensitive.memory_id).privacy_level == PrivacyLevel.SENSITIVE

    mixed_prose = 'Step [1]: {foo} -> {"operations": [{"action": "ADD"}]}'
    assert extract_json_loose(mixed_prose) == {"operations": [{"action": "ADD"}]}

    inspector_source = (
        PROJECT_ROOT / "src" / "memlocket" / "ui" / "inspector.py"
    ).read_text(encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("error", SyntaxWarning)
        compile(inspector_source, "inspector.py", "exec")

    for name in ("README.md", "README_CN.md"):
        readme = (PROJECT_ROOT / name).read_text(encoding="utf-8")
        assert "    ### 4." not in readme

    mcp_source = (
        PROJECT_ROOT / "src" / "memlocket" / "adapters" / "mcp_server.py"
    ).read_text(encoding="utf-8")
    assert 'getattr(sys.stdin, "buffer", sys.stdin)' in mcp_source
    assert 'getattr(sys.stdout, "buffer", sys.stdout)' in mcp_source
    cli_source = (PROJECT_ROOT / "src" / "memlocket" / "cli.py").read_text(encoding="utf-8")
    assert "_STDIN_READ_TIMEOUT_SECONDS" not in cli_source

    marker_dir = tmp_path / "bound-project"
    marker_dir.mkdir()
    (marker_dir / ".memlocket-vault").write_text("work/bound-project\n", encoding="utf-8")
    with MemLocket(tmp_path / "mcp-route.db") as sdk:
        sdk.add("DirectoryRoutingMarker content", vault_id="work/bound-project")
        server = MCPServer(sdk, default_vault="work")
        response = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "memory_recall",
                    "arguments": {"query": "DirectoryRoutingMarker", "cwd": str(marker_dir)},
                },
            }
        )
        payload = json.loads(response["result"]["content"][0]["text"])
        assert payload["report"]["route_source"] == "dir_binding"
        assert payload["report"]["vault"] == "work/bound-project"

    class SlowStream:
        def read(self) -> bytes:
            time.sleep(0.18)
            return b"payload"

    monkeypatch.setenv("MEMLOCKET_STDIN_TIMEOUT_MS", "50")
    assert cli._read_stream_with_timeout(SlowStream()) == b""
    monkeypatch.setenv("MEMLOCKET_STDIN_TIMEOUT_MS", "350")
    assert cli._read_stream_with_timeout(SlowStream()) == b"payload"

    read_fd, write_fd = os.pipe()
    try:
        monkeypatch.setenv("MEMLOCKET_STDIN_TIMEOUT_MS", "120")
        started = time.monotonic()
        assert cli._try_nonblocking_fd_read(read_fd) == b""
        assert time.monotonic() - started >= 0.09
        monkeypatch.setenv("MEMLOCKET_STDIN_TIMEOUT_MS", "350")
        started = time.monotonic()
        assert cli._try_nonblocking_fd_read(read_fd) == b""
        assert time.monotonic() - started >= 0.25
    finally:
        os.close(read_fd)
        os.close(write_fd)

    with MemLocket(tmp_path / "fts-delay.db") as sdk:
        sdk.add("VECTORLESS_MARKER delayed active-id query", vault_id="work")
        calls: list[int] = []
        original_active_ids = sdk.db.get_active_memory_ids

        def spy_active_ids(*args: Any, **kwargs: Any) -> set[str]:
            calls.append(1)
            return original_active_ids(*args, **kwargs)

        monkeypatch.setattr(sdk.db, "get_active_memory_ids", spy_active_ids)
        packed = sdk.pack("VECTORLESS_MARKER", vault_id="work")
        assert packed.report.mode == "fts_only_degraded"
        assert calls == []


# ---------------------------------------------------------------------------
# Group 2: exposure must never self-reinforce
# ---------------------------------------------------------------------------


def test_exposure_only_never_updates_mention_or_decay(tmp_path: Path) -> None:
    fixed_now = datetime.now(UTC)
    with MemLocket(tmp_path / "exposure.db") as sdk:
        item = sdk.add(
            "FalconExposureOnly durable checkpoint marker",
            vault_id="work",
            created_at=_utc_iso(fixed_now),
            last_validated_at=_utc_iso(fixed_now),
        )
        last_trace = None
        for _ in range(20):
            pack = sdk.pack(
                "FalconExposureOnly",
                vault_id="work",
                now_utc=fixed_now,
            )
            last_trace = next(
                trace for trace in pack.report.selected if trace.memory_id == item.memory_id
            )
        stored = sdk.db.get_memory(item.memory_id)
        assert stored is not None
        assert stored.recall_count == 20
        assert stored.last_recalled_at is not None
        assert stored.mention_count == 0
        assert stored.mention_ema == 0.0
        assert stored.last_mentioned_at is None
        assert last_trace is not None
        assert last_trace.freq_boost == 1.0
        assert compute_decay(stored, fixed_now + timedelta(days=60)) < 1.0


# ---------------------------------------------------------------------------
# Group 3: real mention weights, half-life, inheritance, entity hits, ranking
# ---------------------------------------------------------------------------


def test_real_mentions_half_life_inheritance_and_frequency_ranking(tmp_path: Path) -> None:
    with MemLocket(tmp_path / "mentions.db") as sdk:
        ignored = sdk.add("IgnoreSeed target fact", vault_id="work")
        ignore_result = sdk.ingest_turn(
            "IgnoreSeed target fact confirmed",
            vault_id="work",
            llm=PlanLLM(
                {
                    "operations": [
                        {
                            "action": "IGNORE",
                            "target_memory_id": ignored.memory_id,
                            "privacy_level": "normal",
                        }
                    ]
                }
            ),
        )
        assert ignore_result.ignored_count == 1
        ignored_after = sdk.db.get_memory(ignored.memory_id)
        assert ignored_after.mention_count == 1
        assert ignored_after.mention_ema == pytest.approx(1.0, abs=1e-6)

        merged = sdk.add("MergeSeed target fact", vault_id="work")
        merge_result = sdk.ingest_turn(
            "MergeSeed target fact expanded",
            vault_id="work",
            llm=PlanLLM(
                {
                    "operations": [
                        {
                            "action": "MERGE",
                            "target_memory_id": merged.memory_id,
                            "content": "MergeSeed target fact expanded",
                            "privacy_level": "normal",
                            "confidence": 0.95,
                        }
                    ]
                }
            ),
        )
        assert merge_result.operations[0].reason == "MERGED"
        merged_after = sdk.db.get_memory(merged.memory_id)
        assert merged_after.mention_count == 1
        assert merged_after.mention_ema == pytest.approx(1.2, abs=1e-6)

        update_old = sdk.add("UpdateSeed old fact", vault_id="work")
        sdk.reinforce(update_old.memory_id, weight=1.0)
        sdk.reinforce(update_old.memory_id, weight=1.0)
        before_update = sdk.db.get_memory(update_old.memory_id)
        assert before_update.mention_count == 2
        update_result = sdk.ingest_turn(
            "UpdateSeed revised fact",
            vault_id="work",
            llm=PlanLLM(
                {
                    "operations": [
                        {
                            "action": "UPDATE",
                            "target_memory_id": update_old.memory_id,
                            "content": "UpdateSeed revised fact",
                            "privacy_level": "normal",
                            "confidence": 0.95,
                        }
                    ]
                }
            ),
        )
        assert update_result.executed_count == 1
        updated = sdk.db.get_memory(update_result.operations[0].memory_id)
        assert updated is not None
        assert updated.mention_count == before_update.mention_count + 1
        expected_ema = min(
            20.0,
            0.5
            * compute_effective_mention_ema(
                before_update.mention_ema,
                before_update.last_mentioned_at,
                parse_iso_utc(updated.last_mentioned_at or updated.updated_at),
            )
            + 1.0,
        )
        assert updated.mention_ema == pytest.approx(expected_ema, abs=1e-4)
        assert updated.last_mentioned_at is not None

        direct_old = sdk.add("DirectSupersedeSeed old fact", vault_id="work")
        sdk.reinforce(direct_old.memory_id)
        sdk.reinforce(direct_old.memory_id)
        direct_new = sdk.supersede(direct_old.memory_id, "DirectSupersedeSeed new fact")
        assert direct_new.mention_count == 3
        assert direct_new.last_mentioned_at is not None

        entity = sdk.register_entity("HeliosNode", vault_id="work", entity_type="project")
        entity_memory = sdk.add(
            "HeliosNode preferred port 8443",
            vault_id="work",
            entity_ids=[entity.entity_id],
        )
        entity_result = sdk.ingest_turn(
            "HeliosNode preferred port confirmed again",
            vault_id="work",
            llm=PlanLLM(
                {
                    "operations": [
                        {
                            "action": "ADD",
                            "content": "TurnOnlyNote unrelated direct add",
                            "privacy_level": "normal",
                            "confidence": 0.95,
                        }
                    ]
                }
            ),
        )
        assert entity_result.executed_count == 1
        entity_after = sdk.db.get_memory(entity_memory.memory_id)
        assert entity_after.mention_count == 1
        assert entity_after.mention_ema == pytest.approx(0.35, abs=1e-6)

        anchor = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
        decayed = compute_effective_mention_ema(
            2.0,
            _utc_iso(anchor),
            anchor + timedelta(days=14),
        )
        assert abs(decayed - 1.0) < 1e-3

        fixed = _utc_iso(anchor)
        exposure = sdk.add(
            "AuroraGate alpha rollout checklist",
            vault_id="work",
            created_at=fixed,
            last_validated_at=fixed,
        )
        mentioned = sdk.add(
            "AuroraGate beta rollout checklist",
            vault_id="work",
            created_at=fixed,
            last_validated_at=fixed,
        )
        sdk.pack("AuroraGate rollout checklist", vault_id="work", now_utc=anchor)
        for _ in range(3):
            sdk.reinforce(mentioned.memory_id, weight=1.0)
        ranked = sdk.pack(
            "AuroraGate rollout checklist",
            vault_id="work",
            total_budget=2000,
            now_utc=anchor,
        )
        assert ranked.l1_items[0].memory_id == mentioned.memory_id
        trace_by_id = {trace.memory_id: trace for trace in ranked.report.selected}
        mentioned_trace = trace_by_id[mentioned.memory_id]
        exposure_trace = trace_by_id[exposure.memory_id]
        assert mentioned_trace.mention_count == 3
        assert mentioned_trace.mention_ema == pytest.approx(3.0, abs=1e-6)
        assert mentioned_trace.freq_boost > 1.0
        assert mentioned_trace.recall_count >= 1
        assert exposure_trace.freq_boost == 1.0
        assert exposure_trace.mention_count == 0
        dumped_trace = mentioned_trace.model_dump()
        assert {
            "recall_count",
            "mention_count",
            "mention_ema",
            "freq_boost",
        }.issubset(dumped_trace)


# ---------------------------------------------------------------------------
# Group 4: co-occurrence growth and hard privacy isolation
# ---------------------------------------------------------------------------


def test_cooccurrence_growth_and_privacy_isolation(tmp_path: Path) -> None:
    with MemLocket(tmp_path / "cooccur.db") as sdk:
        seed = sdk.add("NebulaSeed unique origin", vault_id="work", memory_type="episodic")
        neighbor = sdk.add(
            "NeighborOrbit unique consequence",
            vault_id="work",
            memory_type="episodic",
        )
        sdk.db.reinforce_cooccurrence_links([seed.memory_id, neighbor.memory_id])
        edges = _cooccur_edges(sdk)
        assert len(edges) == 1
        assert edges[0]["strength"] == pytest.approx(0.55)
        first_pack = sdk.pack("NebulaSeed", vault_id="work")
        assert not any(
            trace.layer == "l1_1hop" and trace.memory_id == neighbor.memory_id
            for trace in first_pack.report.selected
        )

        sdk.db.reinforce_cooccurrence_links([seed.memory_id, neighbor.memory_id])
        sdk.db.reinforce_cooccurrence_links([seed.memory_id, neighbor.memory_id])
        grown = _cooccur_edges(sdk)[0]
        assert grown["strength"] == pytest.approx(0.79)
        second_pack = sdk.pack("NebulaSeed", vault_id="work")
        hop = next(
            trace
            for trace in second_pack.report.selected
            if trace.memory_id == neighbor.memory_id
        )
        assert hop.layer == "l1_1hop"
        assert hop.reason.startswith("1HOP_")

        work_normal = sdk.add("Isolation work normal", vault_id="work")
        life_normal = sdk.add("Isolation life normal", vault_id="life")
        work_sensitive = sdk.add(
            "Isolation work sensitive",
            vault_id="work",
            privacy_level="sensitive",
        )
        work_normal_two = sdk.add("Isolation work normal two", vault_id="work")
        sdk.db.reinforce_cooccurrence_links([work_normal.memory_id, life_normal.memory_id])
        sdk.db.reinforce_cooccurrence_links([work_normal.memory_id, work_sensitive.memory_id])
        sdk.db.reinforce_cooccurrence_links([work_sensitive.memory_id, work_normal_two.memory_id])
        isolated_ids = {
            work_normal.memory_id,
            life_normal.memory_id,
            work_sensitive.memory_id,
            work_normal_two.memory_id,
        }
        for edge in _cooccur_edges(sdk):
            assert not (
                edge["source_id"] in isolated_ids or edge["target_id"] in isolated_ids
            )


# ---------------------------------------------------------------------------
# Group 5: durable pin suggestions, TTL exclusion, and leak-free surfaces
# ---------------------------------------------------------------------------


def test_pin_suggestions_ttl_and_privacy_across_surfaces(tmp_path: Path) -> None:
    with MemLocket(tmp_path / "pins.db") as sdk:
        durable = sdk.add(
            "DurablePinCandidate stable release rule",
            vault_id="work",
            memory_type="procedural",
            confidence=0.92,
        )
        for _ in range(3):
            sdk.reinforce(durable.memory_id)
        ttl_item = sdk.add(
            "TtlPinCandidate temporary release note",
            vault_id="work",
            memory_type="semantic",
            confidence=0.95,
            ttl_hours=24,
        )
        for _ in range(5):
            sdk.reinforce(ttl_item.memory_id)
        sensitive = sdk.add(
            "SensitivePinCandidate private release secret",
            vault_id="life",
            memory_type="procedural",
            privacy_level="sensitive",
            confidence=0.99,
        )
        for _ in range(3):
            sdk.reinforce(sensitive.memory_id)

        default_suggestions = sdk.suggest_pins(vault_id=None)
        ids = {entry["memory_id"] for entry in default_suggestions}
        assert durable.memory_id in ids
        assert ttl_item.memory_id not in ids
        assert sensitive.memory_id not in ids
        assert all("SensitivePinCandidate" not in entry["content"] for entry in default_suggestions)

        normal_pack = sdk.pack("DurablePinCandidate", vault_id="work")
        assert durable.memory_id in {
            entry["memory_id"] for entry in normal_pack.report.pin_suggestions
        }
        mixed_pack = sdk.pack(
            "DurablePinCandidate",
            vault_id="work",
            mixed_secondary="life",
        )
        mixed_ids = {entry["memory_id"] for entry in mixed_pack.report.pin_suggestions}
        assert ttl_item.memory_id not in mixed_ids
        assert sensitive.memory_id not in mixed_ids
        assert "SensitivePinCandidate" not in json.dumps(mixed_pack.report.model_dump())

        from fastapi.testclient import TestClient

        client = TestClient(create_rest_app(sdk, mount_inspector=False))
        rest_response = client.get("/v1/pin-suggestions")
        assert rest_response.status_code == 200
        rest_payload = rest_response.json()
        assert durable.memory_id in {entry["memory_id"] for entry in rest_payload}
        assert ttl_item.memory_id not in {entry["memory_id"] for entry in rest_payload}
        assert sensitive.memory_id not in {entry["memory_id"] for entry in rest_payload}
        assert "SensitivePinCandidate" not in rest_response.text
        assert client.post(
            f"/v1/memories/{durable.memory_id}/reinforce",
            json={"weight": -3},
        ).status_code == 400
        reflect_response = client.post("/v1/reflect", json={"vault_id": "work"})
        assert reflect_response.status_code == 200
        assert "SensitivePinCandidate" not in reflect_response.text

        surface_pin = sdk.add("SurfacePinCandidate normal", vault_id="work", confidence=0.9)
        for _ in range(3):
            sdk.reinforce(surface_pin.memory_id)
        rest_pin = client.post(f"/v1/memories/{surface_pin.memory_id}/pin", json={})
        assert rest_pin.status_code == 200
        assert sdk.db.get_memory(surface_pin.memory_id).is_pinned is True

        server = MCPServer(sdk, default_vault="work")
        mcp_response = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 88,
                "method": "tools/call",
                "params": {
                    "name": "memory_inspect",
                    "arguments": {"view": "pin_suggestions", "vault_id": "life"},
                },
            }
        )
        mcp_text = mcp_response["result"]["content"][0]["text"]
        assert sensitive.memory_id not in mcp_text
        assert "SensitivePinCandidate" not in mcp_text
        mcp_target = sdk.add("MCPReinforceTarget normal", vault_id="work", confidence=0.9)
        mcp_reinforce = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 89,
                "method": "tools/call",
                "params": {
                    "name": "memory_reinforce",
                    "arguments": {"memory_id": mcp_target.memory_id, "weight": 0.5},
                },
            }
        )
        mcp_reinforced = json.loads(mcp_reinforce["result"]["content"][0]["text"])
        assert mcp_reinforced["mention_count"] == 1
        assert mcp_reinforced["mention_ema"] == pytest.approx(0.5, abs=1e-6)

        assert sdk.pin(durable.memory_id) is True
        after_pin = {entry["memory_id"] for entry in sdk.suggest_pins(vault_id="work")}
        assert durable.memory_id not in after_pin
        audit_events = {row["event_type"] for row in sdk.db.list_audit_logs(limit=100)}
        assert "memory_pin" in audit_events

    cli_db = tmp_path / "cli-evolution.db"
    with MemLocket(cli_db) as cli_sdk:
        cli_memory = cli_sdk.add(
            "CliEvolutionCandidate durable command target",
            vault_id="work",
            confidence=0.91,
        )
        for _ in range(3):
            cli_sdk.reinforce(cli_memory.memory_id)

    assert cli.main(["pin-suggestions", "--db", str(cli_db)]) == 0
    assert cli.main(
        ["reinforce", cli_memory.memory_id, "--weight", "0.5", "--db", str(cli_db)]
    ) == 0
    assert cli.main(["pin", cli_memory.memory_id, "--db", str(cli_db)]) == 0
    assert cli.main(["unpin", cli_memory.memory_id, "--db", str(cli_db)]) == 0
    assert cli.main(["reflect", "--vault", "work", "--days", "14", "--db", str(cli_db)]) == 0


# ---------------------------------------------------------------------------
# Group 6: adaptive personal routing, sensitivity side channel, sessions, P95
# ---------------------------------------------------------------------------


def test_adaptive_router_session_side_channel_and_500_p95(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "adaptive.db"
    with MemLocket(db_path) as sdk:
        for index in range(4):
            sdk.add(f"ZephyrKernel work module variant {index}", vault_id="work")
        for index in range(4):
            sdk.add(f"手冲手磨 life preference variant {index}", vault_id="life")
        for index in range(4):
            sdk.add(
                f"PrivateTokenXYZ sensitive life variant {index}",
                vault_id="life",
                privacy_level="sensitive",
            )

        calls = {"scan": 0}
        original_scan = sdk.db.iter_non_sensitive_active_domain_tokens

        def counting_scan() -> list[tuple[str, str]]:
            calls["scan"] += 1
            return original_scan()

        monkeypatch.setattr(sdk.db, "iter_non_sensitive_active_domain_tokens", counting_scan)
        work_route = sdk.router.route("ZephyrKernel")
        assert work_route.source == "adaptive_corpus"
        assert work_route.primary_vault == "work"
        life_route = sdk.router.route("手冲手磨")
        assert life_route.source == "adaptive_corpus"
        assert life_route.primary_vault == "life"
        assert calls["scan"] == 1
        mixed_route = sdk.router.route("ZephyrKernel 手冲手磨")
        assert mixed_route.source == "adaptive_corpus"
        assert mixed_route.is_mixed is True
        assert {mixed_route.primary_vault, mixed_route.secondary_vault} == {"work", "life"}
        assert calls["scan"] == 1

        private_route = sdk.router.route("PrivateTokenXYZ")
        assert private_route.source != "adaptive_corpus"
        assert private_route.primary_vault == "work"
        profile_json = json.dumps(sdk.router.explain_corpus_profile(), ensure_ascii=False).lower()
        assert "privatetokenxyz" not in profile_json

        sdk.add("ZephyrKernel newly written corpus version", vault_id="work")
        refreshed = sdk.router.route("ZephyrKernel")
        assert refreshed.source == "adaptive_corpus"
        assert calls["scan"] == 2

    with MemLocket(db_path) as first_process, MemLocket(db_path) as second_process:
        session_id = "cross-process-session"
        first_pack = first_process.pack("ZephyrKernel", session_id=session_id)
        assert first_pack.report.vault == "work"
        assert first_pack.report.route_source == "adaptive_corpus"

        drift_one = second_process.pack("手冲手磨", session_id=session_id)
        assert drift_one.report.vault == "work"
        assert drift_one.report.route_source == "session_sticky"
        persisted = first_process.db.get_session_route(session_id)
        assert persisted is not None
        assert persisted["primary_vault"] == "work"
        assert persisted["drift_vault"] == "life"
        assert persisted["drift_streak"] == 1

        drift_two = first_process.pack("手冲手磨", session_id=session_id)
        assert drift_two.report.vault == "life"
        assert first_process.db.get_session_route(session_id)["primary_vault"] == "life"

    with MemLocket(tmp_path / "p95.db") as perf:
        for index in range(500):
            perf.add(
                f"ScaleGate document {index} topic_{index % 25} stable work note",
                vault_id="work",
                memory_type="semantic" if index % 2 == 0 else "episodic",
            )
        latencies: list[float] = []
        for index in range(30):
            packed = perf.pack(
                f"ScaleGate topic_{index % 25}",
                vault_id="work",
                total_budget=1500,
            )
            assert packed.report.mode == "fts_only_degraded"
            latencies.append(packed.report.latency_ms)
        latencies.sort()
        p95 = latencies[math.ceil(0.95 * len(latencies)) - 1]
        print(f"\n[v0.2 500-memory offline FTS5] P95={p95:.2f} ms")
        assert p95 < 30.0


# ---------------------------------------------------------------------------
# Group 7: v2 migration, correction capture, offline and LLM reflection
# ---------------------------------------------------------------------------


def test_schema_v3_migration_correction_and_reflection(tmp_path: Path) -> None:
    legacy_path = tmp_path / "legacy-v2.db"
    connection = sqlite3.connect(legacy_path)
    connection.executescript(
        """
        CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
        INSERT INTO meta VALUES ('schema_version', '2');
        INSERT INTO meta VALUES ('tokenizer_mode', 'cjk_bigram_v1');
        CREATE TABLE vaults(
            vault_id TEXT PRIMARY KEY,
            parent_vault TEXT,
            description TEXT DEFAULT '',
            created_at TEXT NOT NULL
        );
        INSERT INTO vaults VALUES ('work', NULL, '', '2026-01-01T00:00:00.000000Z');
        CREATE TABLE memories(
            memory_id TEXT PRIMARY KEY,
            vault_id TEXT NOT NULL,
            memory_type TEXT NOT NULL,
            privacy_level TEXT NOT NULL DEFAULT 'normal',
            status TEXT NOT NULL DEFAULT 'active',
            content TEXT NOT NULL,
            context_scope TEXT DEFAULT '',
            fts_tokens TEXT NOT NULL,
            is_pinned INTEGER NOT NULL DEFAULT 0,
            confidence REAL NOT NULL DEFAULT 0.85,
            valid_from TEXT NOT NULL,
            valid_to TEXT,
            superseded_by TEXT,
            ttl_expires_at TEXT,
            source_session TEXT DEFAULT '',
            source_msg_id TEXT DEFAULT '',
            raw_excerpt TEXT DEFAULT '',
            write_reason TEXT DEFAULT '',
            recall_count INTEGER NOT NULL DEFAULT 0,
            last_recalled_at TEXT,
            last_validated_at TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            schema_version INTEGER NOT NULL DEFAULT 2
        );
        INSERT INTO memories(
            memory_id, vault_id, memory_type, privacy_level, status, content,
            context_scope, fts_tokens, confidence, valid_from,
            last_validated_at, created_at, updated_at, schema_version
        ) VALUES(
            'LEGACYV2ROW1', 'work', 'semantic', 'normal', 'active',
            'LegacyAlpha durable checkpoint', '', 'legacyalpha durable checkpoint',
            0.91, '2026-01-01T00:00:00.000000Z',
            '2026-01-01T00:00:00.000000Z', '2026-01-01T00:00:00.000000Z',
            '2026-01-01T00:00:00.000000Z', 2
        );
        """
    )
    connection.commit()
    connection.close()

    with MemLocket(legacy_path) as migrated:
        assert SCHEMA_VERSION == 3
        assert migrated.db._schema_state_is_current() is True
        columns = {
            str(row["name"])
            for row in migrated.db._conn.execute("PRAGMA table_info(memories)").fetchall()
        }
        assert {"mention_count", "mention_ema", "last_mentioned_at"}.issubset(columns)
        item = migrated.db.get_memory("LEGACYV2ROW1")
        assert item is not None
        assert item.content == "LegacyAlpha durable checkpoint"
        assert item.schema_version == 3
        assert item.mention_count == 0
        assert item.mention_ema == 0.0
        assert item.last_mentioned_at is None
        assert migrated.db.fts_search("LegacyAlpha")
        assert migrated.db._conn.execute(
            "SELECT value FROM meta WHERE key = 'schema_version'"
        ).fetchone()[0] == "3"
        assert json.loads(migrated.export_json())["schema_version"] == 3

        v2_payload = {
            "schema_version": 2,
            "vaults": [],
            "entities": [],
            "memories": [
                {
                    "memory_id": "IMPORTEDV2ROW1",
                    "vault_id": "work",
                    "memory_type": "semantic",
                    "privacy_level": "normal",
                    "status": "active",
                    "content": "Imported v2 defaults",
                    "schema_version": 2,
                }
            ],
            "memory_entities": [],
            "links": [],
            "memory_links": [],
        }
        stats = migrated.import_json(json.dumps(v2_payload))
        assert stats["memories"] == 1
        imported = migrated.db.get_memory("IMPORTEDV2ROW1")
        assert imported is not None
        assert imported.mention_count == 0
        assert imported.schema_version == 3

    assert prefilter_turn("以后一律使用严格模式").correction_hint is True
    assert prefilter_turn("普通说明", "以后一律污染助手文本").correction_hint is False

    with MemLocket(tmp_path / "reflect.db") as sdk:
        correction_plan = PlanLLM(
            {
                "operations": [
                    {
                        "action": "ADD",
                        "content": "以后一律先做对抗式回归再发布",
                        "memory_type": "procedural",
                        "privacy_level": "normal",
                        "confidence": 0.96,
                    }
                ]
            }
        )
        correction_result = sdk.ingest_turn(
            "以后一律先做对抗式回归再发布",
            vault_id="work",
            llm=correction_plan,
        )
        assert correction_result.executed_count == 1
        seeded = sdk.db.get_memory(correction_result.operations[0].memory_id)
        assert seeded is not None
        assert seeded.mention_count == 1
        assert seeded.mention_ema == pytest.approx(1.0, abs=1e-6)
        assert seeded.last_mentioned_at is not None

        pin_candidate = sdk.add(
            "ReflectPinCandidate durable practice",
            vault_id="work",
            memory_type="procedural",
        )
        for _ in range(3):
            sdk.reinforce(pin_candidate.memory_id)
        low_utility = sdk.add(
            "ReflectLowExposure marker never mentioned",
            vault_id="work",
            memory_type="semantic",
        )
        for _ in range(5):
            sdk.pack("ReflectLowExposure", vault_id="work")

        entity = sdk.register_entity("ReflectClusterEntity", vault_id="work")
        episodic_one = sdk.add(
            "ReflectCluster episodic alpha observation",
            vault_id="work",
            memory_type="episodic",
            entity_ids=[entity.entity_id],
        )
        episodic_two = sdk.add(
            "ReflectCluster episodic beta observation",
            vault_id="work",
            memory_type="episodic",
            entity_ids=[entity.entity_id],
        )
        sensitive_entity = sdk.register_entity("SecretClusterEntity", vault_id="work")
        sensitive_one = sdk.add(
            "ReflectSensitiveSecret alpha",
            vault_id="work",
            memory_type="episodic",
            privacy_level="sensitive",
            entity_ids=[sensitive_entity.entity_id],
        )
        sensitive_two = sdk.add(
            "ReflectSensitiveSecret beta",
            vault_id="work",
            memory_type="episodic",
            privacy_level="sensitive",
            entity_ids=[sensitive_entity.entity_id],
        )
        for memory_id in (sensitive_one.memory_id, sensitive_two.memory_id):
            for _ in range(3):
                sdk.reinforce(memory_id)

        offline = sdk.reflect(vault_id="work", apply=False)
        assert pin_candidate.memory_id in {
            entry["memory_id"] for entry in offline["pin_suggestions"]
        }
        assert low_utility.memory_id in {
            entry["memory_id"] for entry in offline["low_utility_candidates"]
        }
        cluster_ids = {
            memory_id
            for cluster in offline["cooccurrence_clusters"]
            for memory_id in cluster["memory_ids"]
        }
        assert {episodic_one.memory_id, episodic_two.memory_id}.issubset(cluster_ids)
        assert sensitive_one.memory_id not in cluster_ids
        assert "ReflectSensitiveSecret" not in json.dumps(offline, ensure_ascii=False)

        class ReflectionLLM:
            def __init__(self) -> None:
                self.prompts: list[str] = []

            def chat_json(
                self,
                system_prompt: str,
                user_prompt: str,
                max_tokens: int | None = None,
            ) -> tuple[Any, dict[str, Any]]:
                self.prompts.append(user_prompt)
                payload = json.loads(user_prompt)
                source_ids = payload["clusters"][0]["memory_ids"]
                return {
                    "rules": [
                        {
                            "content": "Run one focused adversarial regression before release",
                            "memory_type": "procedural",
                            "source_memory_ids": source_ids,
                            "confidence": 0.93,
                            "reason": "Repeated episodic cluster",
                        }
                    ]
                }, {"mock_transport": True}

        llm = ReflectionLLM()
        before_count = len(sdk.db.list_all_memories())
        draft_only = sdk.reflect(vault_id="work", llm=llm, apply=False)
        assert len(draft_only["draft_rules"]) == 1
        assert draft_only["applied_rule_ids"] == []
        assert len(sdk.db.list_all_memories()) == before_count
        assert "ReflectSensitiveSecret" not in "\n".join(llm.prompts)

        applied = sdk.reflect(vault_id="work", llm=llm, apply=True)
        assert len(applied["applied_rule_ids"]) == 1
        new_rule = sdk.db.get_memory(applied["applied_rule_ids"][0])
        assert new_rule is not None
        assert new_rule.write_reason == "reflect:distilled"
        derived_edges = [
            link
            for link in sdk.db.list_all_links()
            if link["source_id"] == new_rule.memory_id
            and link["relation_type"] == "derived_from"
        ]
        assert len(derived_edges) >= 2
        assert all(link["strength"] == pytest.approx(0.85) for link in derived_edges)

# ---------------------------------------------------------------------------
# Antigravity reproduction closures: six targeted adversarial regressions
# ---------------------------------------------------------------------------


def test_reflect_privacy_monotonicity_and_sensitive_audit_redaction(tmp_path: Path) -> None:
    class SensitiveClusterLLM:
        def chat_json(
            self,
            system_prompt: str,
            user_prompt: str,
            max_tokens: int | None = None,
        ) -> tuple[Any, dict[str, Any]]:
            payload = json.loads(user_prompt)
            rules = []
            for cluster in payload["clusters"]:
                rules.append(
                    {
                        "content": "SENSITIVE_RULE_BODY distilled rule",
                        "memory_type": "procedural",
                        "source_memory_ids": cluster["memory_ids"],
                        "confidence": 0.92,
                        "reason": "sensitive cluster pattern",
                    }
                )
            return {"rules": rules}, {"mock_transport": True}

    with MemLocket(tmp_path / "sensitive-reflect.db") as sdk:
        entity = sdk.register_entity("SensitiveClusterEntity", vault_id="work")
        source_a = sdk.add(
            "SENSITIVE_SOURCE_ALPHA body text",
            vault_id="work",
            memory_type="episodic",
            privacy_level="sensitive",
            entity_ids=[entity.entity_id],
        )
        source_b = sdk.add(
            "SENSITIVE_SOURCE_BETA body text",
            vault_id="work",
            memory_type="episodic",
            privacy_level="sensitive",
            entity_ids=[entity.entity_id],
        )
        report = sdk.reflect(
            vault_id="work",
            llm=SensitiveClusterLLM(),
            apply=True,
            include_sensitive=True,
        )
        assert len(report["applied_rule_ids"]) == 1
        rule = sdk.db.get_memory(report["applied_rule_ids"][0])
        assert rule is not None
        assert rule.privacy_level == PrivacyLevel.SENSITIVE

        logs = sdk.db.list_audit_logs(event_type="reflect")
        assert logs
        audit_payload = logs[0]["report"]
        audit_blob = json.dumps(audit_payload, ensure_ascii=False)
        assert source_a.content not in audit_blob
        assert source_b.content not in audit_blob
        assert "SENSITIVE_RULE_BODY" not in audit_blob
        assert audit_payload["audit_scope"] == "ids_and_stats_only"

        def has_content_key(value: Any) -> bool:
            if isinstance(value, dict):
                return "content" in value or any(
                    has_content_key(child) for child in value.values()
                )
            if isinstance(value, list):
                return any(has_content_key(child) for child in value)
            return False

        assert has_content_key(audit_payload) is False

    class PublicClusterLLM:
        def chat_json(
            self,
            system_prompt: str,
            user_prompt: str,
            max_tokens: int | None = None,
        ) -> tuple[Any, dict[str, Any]]:
            payload = json.loads(user_prompt)
            cluster = payload["clusters"][0]
            return {
                "rules": [
                    {
                        "content": "PUBLIC_RULE_BODY inherited privacy",
                        "memory_type": "procedural",
                        "source_memory_ids": cluster["memory_ids"],
                        "confidence": 0.90,
                        "reason": "public cluster pattern",
                    }
                ]
            }, {"mock_transport": True}

    with MemLocket(tmp_path / "public-reflect.db") as sdk:
        entity = sdk.register_entity("PublicClusterEntity", vault_id="work")
        for suffix in ("alpha", "beta"):
            sdk.add(
                f"PUBLIC_SOURCE_{suffix.upper()} body text",
                vault_id="work",
                memory_type="episodic",
                privacy_level="public",
                entity_ids=[entity.entity_id],
            )
        report = sdk.reflect(vault_id="work", llm=PublicClusterLLM(), apply=True)
        rule = sdk.db.get_memory(report["applied_rule_ids"][0])
        assert rule is not None
        assert rule.privacy_level == PrivacyLevel.PUBLIC


def test_short_term_pinned_merge_preserves_sensitive_privacy(tmp_path: Path) -> None:
    with MemLocket(tmp_path / "short-term-privacy.db") as sdk:
        pinned = sdk.add(
            "Durable pinned normal rule",
            vault_id="work",
            is_pinned=True,
        )
        plan = PlanLLM(
            {
                "operations": [
                    {
                        "action": "MERGE",
                        "target_memory_id": pinned.memory_id,
                        "content": "今天临时出现的敏感挑战者",
                        "privacy_level": "sensitive",
                        "confidence": 0.96,
                    }
                ]
            }
        )
        result = sdk.ingest_turn(
            "今天临时出现的敏感挑战者",
            vault_id="work",
            llm=plan,
        )
        assert result.downgraded_count == 1
        assert result.operations[0].reason == "GUARD_SHORT_TERM_NO_OVERWRITE_LONG_TERM"
        short_item = sdk.db.get_memory(result.operations[0].memory_id)
        original = sdk.db.get_memory(pinned.memory_id)
        assert short_item is not None and original is not None
        assert short_item.privacy_level == PrivacyLevel.SENSITIVE
        assert short_item.ttl_expires_at is not None
        assert original.privacy_level == PrivacyLevel.NORMAL
        assert original.status == MemoryStatus.ACTIVE
        assert len(sdk.db.list_all_memories()) == 2


def test_selected_trace_reports_effective_mention_ema_in_all_four_layers(
    tmp_path: Path,
) -> None:
    anchor = datetime.now(UTC)
    old_iso = _utc_iso(anchor - timedelta(days=14))
    pack_now = anchor
    pack_now_iso = _utc_iso(pack_now)
    with MemLocket(tmp_path / "effective-trace.db") as sdk:
        pinned = sdk.add(
            "PinnedTraceMarker core",
            vault_id="work",
            is_pinned=True,
            created_at=_utc_iso(anchor - timedelta(days=20)),
        )
        seed = sdk.add(
            "TraceQueryToken seed fact",
            vault_id="work",
            created_at=_utc_iso(anchor - timedelta(days=20)),
        )
        neighbor = sdk.add(
            "NeighborOrbitOnly linked fact",
            vault_id="work",
            created_at=_utc_iso(anchor - timedelta(days=20)),
        )
        for item in (pinned, seed, neighbor):
            sdk.db.record_memory_mention(
                [item.memory_id],
                weight=4.0,
                now_iso=old_iso,
            )
        sdk.db.add_link(
            seed.memory_id,
            neighbor.memory_id,
            relation_type="related_to",
            strength=0.90,
        )
        staged = MemoryItem(
            vault_id="work",
            memory_type="episodic",
            status=MemoryStatus.STAGING,
            content="StagingTraceMarker hot buffer",
            mention_count=1,
            mention_ema=4.0,
            last_mentioned_at=old_iso,
            valid_from=pack_now_iso,
            last_validated_at=pack_now_iso,
            created_at=pack_now_iso,
            updated_at=pack_now_iso,
        )
        sdk.db.insert_memory(staged)

        pack = sdk.pack(
            "TraceQueryToken",
            vault_id="work",
            now_utc=pack_now,
            total_budget=2000,
        )
        traces = {trace.memory_id: trace for trace in pack.report.selected}
        for item in (pinned, seed, neighbor, staged):
            assert item.memory_id in traces
            assert traces[item.memory_id].mention_ema == pytest.approx(2.0, abs=1e-4)

        assert traces[pinned.memory_id].freq_boost == 1.0
        assert traces[staged.memory_id].freq_boost == 1.0
        expected_boost = 1.0 + 0.35 * min(
            1.0,
            math.log1p(2.0) / math.log1p(5.0),
        )
        assert traces[seed.memory_id].freq_boost == pytest.approx(
            expected_boost, abs=1e-6
        )
        assert traces[neighbor.memory_id].freq_boost == pytest.approx(
            expected_boost, abs=1e-6
        )
        assert traces[neighbor.memory_id].layer == "l1_1hop"


def test_external_corpus_refresh_and_session_single_source(tmp_path: Path) -> None:
    db_path = tmp_path / "cross-process-refresh.db"
    with MemLocket(db_path) as writer, MemLocket(db_path) as reader:
        for index in range(4):
            writer.add(
                f"ExternalWorkToken work variant {index}",
                vault_id="work",
            )
        warm = reader.router.route("neutral warmup query")
        assert warm.source == "fallback"

        for index in range(8):
            writer.add(
                f"ExternalRefreshToken life variant {index}",
                vault_id="life",
            )
        refreshed = reader.router.route("ExternalRefreshToken")
        assert refreshed.source == "adaptive_corpus"
        assert refreshed.primary_vault == "life"

        session_id = "external-session"
        first_session = reader.pack("ExternalRefreshToken", session_id=session_id)
        assert first_session.report.vault == "life"
        assert first_session.report.route_source == "adaptive_corpus"

        writer.db.upsert_session_route(session_id, "work", None, 0)
        second_session = reader.pack("ExternalWorkToken", session_id=session_id)
        assert second_session.report.vault == "work"
        assert not hasattr(reader.router, "_session_vault")
        assert not hasattr(reader.router, "_session_drift")


def test_nan_and_inf_rejected_across_sdk_rest_mcp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi.testclient import TestClient

    with MemLocket(tmp_path / "finite.db") as sdk:
        item = sdk.add("FiniteValidationTarget", vault_id="work")
        for bad in (math.nan, math.inf, -math.inf):
            with pytest.raises(ValueError):
                sdk.reinforce(item.memory_id, weight=bad)

        server = MCPServer(sdk, default_vault="work")
        for bad in ("nan", "inf", "-inf"):
            response = server.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 91,
                    "method": "tools/call",
                    "params": {
                        "name": "memory_reinforce",
                        "arguments": {
                            "memory_id": item.memory_id,
                            "weight": bad,
                        },
                    },
                }
            )
            assert response["result"]["isError"] is True
            assert "finite" in response["result"]["content"][0]["text"]

        client = TestClient(create_rest_app(sdk, mount_inspector=False))
        for bad in ("nan", "inf", "-inf"):
            response = client.post(
                f"/v1/memories/{item.memory_id}/reinforce",
                json={"weight": bad},
            )
            assert response.status_code == 400
        confidence_response = client.post(
            "/v1/memories",
            json={"content": "NonFiniteConfidence", "confidence": "inf"},
        )
        assert confidence_response.status_code == 400

        def raise_value_error(*args: Any, **kwargs: Any) -> dict[str, Any]:
            raise ValueError("forced finite validation failure")

        monkeypatch.setattr(sdk, "reinforce", raise_value_error)
        mapped = client.post(
            f"/v1/memories/{item.memory_id}/reinforce",
            json={"weight": 1.0},
        )
        assert mapped.status_code == 400
        assert "forced finite validation failure" in mapped.text


def test_temporal_filters_and_inspector_retry_refresh(tmp_path: Path) -> None:
    now = datetime.now(UTC)
    now_iso = _utc_iso(now)
    with MemLocket(tmp_path / "temporal-filters.db") as sdk:
        healthy = sdk.add(
            "TemporalHealthyToken durable rule",
            vault_id="work",
            created_at=_utc_iso(now - timedelta(days=2)),
        )
        future = sdk.add(
            "TemporalFutureToken future rule",
            vault_id="work",
            created_at=_utc_iso(now + timedelta(days=1)),
        )
        expired = sdk.add(
            "TemporalExpiredToken expired rule",
            vault_id="work",
            created_at=_utc_iso(now - timedelta(days=2)),
            ttl_expires_at=_utc_iso(now - timedelta(days=1)),
        )
        for item in (healthy, future, expired):
            for _ in range(3):
                sdk.reinforce(item.memory_id)

        pin_ids = {
            item.memory_id
            for item in sdk.db.list_pin_candidates(["work"], now_iso=now_iso)
        }
        assert pin_ids == {healthy.memory_id}
        assert future.memory_id not in pin_ids
        assert expired.memory_id not in pin_ids
        assert {
            entry["memory_id"]
            for entry in sdk.suggest_pins(vault_id="work", now_utc=now)
        } == {healthy.memory_id}

        healthy_low = sdk.add(
            "TemporalHealthyLow exposure only",
            vault_id="work",
            created_at=_utc_iso(now - timedelta(days=2)),
        )
        future_low = sdk.add(
            "TemporalFutureLow exposure only",
            vault_id="work",
            created_at=_utc_iso(now + timedelta(days=1)),
        )
        expired_low = sdk.add(
            "TemporalExpiredLow exposure only",
            vault_id="work",
            created_at=_utc_iso(now - timedelta(days=2)),
            ttl_expires_at=_utc_iso(now - timedelta(days=1)),
        )
        for item in (healthy_low, future_low, expired_low):
            for _ in range(5):
                sdk.db.bump_recall_stats([item.memory_id])
        low_ids = {
            item.memory_id
            for item in sdk.db.list_low_utility_candidates(
                vault_id="work",
                min_recall=5,
                now_iso=now_iso,
            )
        }
        assert low_ids == {healthy_low.memory_id}

        token_blob = " ".join(
            tokens
            for _vault_id, tokens in sdk.db.iter_non_sensitive_active_domain_tokens(
                now_iso=now_iso
            )
        )
        assert "temporalhealthytoken" in token_blob
        assert "temporalfuturetoken" not in token_blob
        assert "temporalexpiredtoken" not in token_blob

    html = render_inspector_html()
    assert 'loadReviews();loadPinSuggestions()">重试连接' in html


def test_entity_alias_fts_partial_recall_and_compound_prefilter(tmp_path: Path) -> None:
    with MemLocket(tmp_path / "fts-entity-alias.db") as sdk:
        ent = sdk.register_entity(
            "汇报格式",
            vault_id="work",
            aliases=["引用格式", "进度百分比"],
        )
        mem = sdk.add(
            "状态同步需给出完成比例与剩余清单",
            vault_id="work",
            memory_type="procedural",
            entity_ids=[ent.entity_id],
        )
        # Partial 2-gram "汇报" appears only inside entity "汇报格式", not in content.
        pack = sdk.pack("汇报一下当前做到哪了", vault_id="work")
        assert any(item.memory_id == mem.memory_id for item in pack.l1_items)
        # Alias 2-gram "引用" also hits FTS5 cleanly.
        pack_alias = sdk.pack("引用规范怎么写", vault_id="work")
        assert any(item.memory_id == mem.memory_id for item in pack_alias.l1_items)

    # Compound Chinese pure-acknowledgment turns skip LLM noise; substantive turns do not.
    for noise in ("好的谢谢", "收到，没问题", "嗯嗯好的收到", "知道了", "行，那就这样"):
        assert prefilter_turn(noise).action == "skip_noise"
    assert prefilter_turn("好的，改用 PostgreSQL 吧").action == "ingest"
    assert prefilter_turn("别再问我确认细节了").correction_hint is True
    assert prefilter_turn("千万别这样写，以后都先给结论").correction_hint is True


def test_import_jsonl_idempotency_bitemporal_replaces_and_cli(tmp_path: Path) -> None:
    jsonl_file = tmp_path / "rules.jsonl"
    rows = [
        {
            "id": "rule-old",
            "vault_id": "work",
            "memory_type": "procedural",
            "privacy_level": "normal",
            "content": "Legacy rule: always pause before running tests",
            "entities": ["ExecutionPolicy"],
            "aliases": ["LegacyFlow"],
        },
        {
            "id": "rule-new",
            "vault_id": "work",
            "memory_type": "procedural",
            "privacy_level": "normal",
            "is_pinned": True,
            "content": "Current rule: run tests automatically before reporting",
            "entities": ["ExecutionPolicy"],
            "aliases": ["AutoFlow"],
            "replaces": "rule-old",
        },
        {
            "id": "rule-secret",
            "vault_id": "life",
            "memory_type": "semantic",
            "privacy_level": "sensitive",
            "content": "Private personal note kept sensitive",
            "entities": ["PrivateTopic"],
        },
    ]
    jsonl_file.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )

    db_path = tmp_path / "jsonl-import.db"
    assert cli.main(["import", str(jsonl_file), "--db", str(db_path)]) == 0
    with MemLocket(db_path) as sdk:
        all_rows = sdk.db.list_all_memories()
        by_reason = {m.write_reason: m for m in all_rows}
        assert by_reason["import:jsonl:rule-old"].status == MemoryStatus.DEPRECATED
        assert by_reason["import:jsonl:rule-new"].status == MemoryStatus.ACTIVE
        assert by_reason["import:jsonl:rule-new"].is_pinned is True
        assert by_reason["import:jsonl:rule-secret"].privacy_level == PrivacyLevel.SENSITIVE

        # Re-importing with skip_existing is 100% idempotent.
        again = sdk.import_jsonl(jsonl_file.read_text(encoding="utf-8"), merge_strategy="skip_existing")
        assert again["memories"] == 0
        assert again["skipped"] == 3


def test_structural_denoising_entity_dedup_bm25_prune_oversized_and_imbalanced_router(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "denoise.db"
    with MemLocket(db_path) as sdk:
        # 1. Case-insensitive entity upsert prevents duplicate entity rows in the same vault.
        e1 = sdk.db.upsert_entity("work", "VectorStore", aliases=["索引引擎", "vs"])
        e2 = sdk.db.upsert_entity("work", "vectorstore", aliases=["VS", "检索服务"])
        assert e1.entity_id == e2.entity_id
        assert e2.canonical_name == "VectorStore"
        assert len([a for a in e2.aliases if a.casefold() == "vs"]) == 1

        # Legacy DB duplicate cleanup via deduplicate_entities()
        with sdk.db.transaction() as conn:
            conn.execute(
                "INSERT INTO entities(entity_id, vault_id, canonical_name, aliases_json, entity_type) VALUES (?, ?, ?, ?, ?)",
                ("dup-ent-1", "work", "vectorstore", json.dumps(["legacy_alias"], ensure_ascii=False), "other"),
            )
        merged = sdk.db.deduplicate_entities()
        assert merged == 1
        ents = [e for e in sdk.db.list_all_entities() if e.canonical_name.casefold() == "vectorstore"]
        assert len(ents) == 1
        assert "legacy_alias" in ents[0].aliases

        # 2. Relative BM25 tail pruning drops weak single-word FTS-only noise when >=3 hits exist.
        strong = sdk.add(
            "读取和渲染 PDF 文档必须使用 FastPDF 库，禁用旧接口名",
            vault_id="work",
        )
        weak = sdk.add(
            "年度季度汇报文件模板需要检查页码和目录，也支持导出 PDF",
            vault_id="work",
        )
        weak2 = sdk.add(
            "归档交接清单一律保存备份，必要时另存一份 PDF 副本",
            vault_id="work",
        )
        # Add filler work memories so IDF differentiates "fastpdf/读取/渲染" from "PDF"
        for idx in range(25):
            sdk.add(f"日常工作项目条目 {idx}：归档编号与交付记录", vault_id="work")
        pack = sdk.pack("PDF 读取和渲染使用 FastPDF 什么库", vault_id="work", total_budget=600)
        packed_ids = {m.memory_id for m in pack.l1_items}
        assert strong.memory_id in packed_ids
        assert weak.memory_id not in packed_ids
        assert weak2.memory_id not in packed_ids
        assert any(
            t.memory_id == weak.memory_id and t.reason == "LOW_RELEVANCE"
            for t in pack.report.excluded
        )

        # 3. Oversized top-1 hit is head-truncated instead of dropped when L1 is empty.
        long_mem = sdk.add(
            "MegaToolSkill 安装配置与用法说明：" + ("详细参数与模板目录说明。" * 80),
            vault_id="work",
        )
        tight_pack = sdk.pack("MegaToolSkill 安装配置", vault_id="work", total_budget=220)
        assert len(tight_pack.l1_items) >= 1
        assert tight_pack.l1_items[0].memory_id == long_mem.memory_id
        assert tight_pack.l1_items[0].content.endswith("... [truncated]")
        assert tight_pack.report.tokens_used["total"] <= 220
        assert any(
            s.memory_id == long_mem.memory_id and s.reason == "TOP_RRF_TRUNCATED"
            for s in tight_pack.report.selected
        )

        # 4. Class-imbalanced adaptive router (28 work vs 4 life): work-only tokens stay positive,
        #    pure-digit tokens are excluded, and shared tokens do not bias toward the smaller vault.
        for idx in range(4):
            sdk.add(f"手冲咖啡风味笔记 2026 第{idx}次记录，日常工作节奏分享", vault_id="life")
        profile = sdk.router.explain_corpus_profile(top_n=50)
        assert "2026" not in profile["weights"]["work"]
        assert "2026" not in profile["weights"]["life"]
        # "归档" appears only in work (25 docs) -> must have positive weight.
        assert profile["weights"]["work"].get("归档", 0.0) > 0.65
        # "手冲" appears only in life (4 docs) -> must have negative weight.
        assert profile["weights"]["life"].get("手冲", 0.0) < -0.65
        # Ambiguous "预算" in life query no longer forces work tie-break.
        life_route = sdk.router.route("穿搭预算和风格")
        assert life_route.primary_vault == "life"
        assert life_route.is_mixed is False

        # 5. LLM inflow/consolidation gatekeeper prompt explicitly governs stack-trace IGNORE
        #    and forbids repeating superseded/obsolete plans inside updated memory content.
        from memlocket.core.ingest import _SYSTEM_PROMPT

        assert "报错堆栈" in _SYSTEM_PROMPT
        assert "IGNORE" in _SYSTEM_PROMPT
        assert "严禁在 content 中提及" in _SYSTEM_PROMPT


def test_v022_hybrid_denoising_stage2_trace_gate_and_jsonl_vectors(tmp_path: Path) -> None:
    """Verify v0.2.2 structural denoising, conflict fallback, JSONL vectors, and LLM retry."""
    from memlocket.core.ingest import gather_conflict_candidates, prefilter_turn
    from memlocket.core.llm import LLMConfig, OpenAICompatLLM
    from memlocket.core.vector import HashTestEmbedder

    # 1. Hybrid retrieval drops low-similarity vector-only collisions on unrelated queries
    #    while preserving genuine matches and auditing every drop as LOW_RELEVANCE.
    with MemLocket(tmp_path / "denoise_hybrid.db", embedder=HashTestEmbedder(dim=256)) as sdk:
        coding = sdk.add(
            "代码交付先给最小可运行示例和逐步说明；出错先给诊断命令；优先 MVP。",
            vault_id="work",
            memory_type="procedural",
        )
        noise_a = sdk.add(
            "工具选型前先核算费用；优先采用成熟开源方案，不足时再考虑自研。",
            vault_id="work",
            memory_type="procedural",
        )
        noise_b = sdk.add(
            "自动化流程默认走完常规步骤；遇到授权确认节点交回人工处理。",
            vault_id="work",
            memory_type="procedural",
        )
        noise_c = sdk.add(
            "夜间批处理脚本定时运行；次日由团队统一验收日志输出。",
            vault_id="work",
            memory_type="procedural",
        )
        # Seed realistic vault background so SQLite FTS5 BM25 IDF reflects a real workspace.
        for idx in range(16):
            sdk.add(
                f"合成测试规则编号 {idx}：项目目录结构、构建日志与发布规范保持统一风格。",
                vault_id="work",
                memory_type="semantic",
            )

        # Unrelated chitchat must not pull vector-only hash collisions into L1.
        chitchat_pack = sdk.pack("随便聊聊天气", vault_id="work")
        assert len(chitchat_pack.l1_items) == 0

        # Focused query selects the true match and prunes weak single-bigram & vec-only tails.
        focused_pack = sdk.pack("MVP 代码 诊断命令 可运行示例", vault_id="work")
        selected_ids = {item.memory_id for item in focused_pack.l1_items}
        assert coding.memory_id in selected_ids
        assert noise_a.memory_id not in selected_ids
        assert noise_b.memory_id not in selected_ids
        assert noise_c.memory_id not in selected_ids
        assert any(
            trace.reason == "LOW_RELEVANCE"
            for trace in focused_pack.report.excluded
        )

    # 2. Stage-2 pure error-trace gate blocks raw stack traces deterministically
    #    without altering Stage-1 prefilter_turn's "ingest" contract.
    class _AlwaysAddLLM:
        def chat_json(self, system_prompt: str, user_prompt: str, max_tokens: int | None = None):
            return (
                {
                    "operations": [
                        {
                            "action": "ADD",
                            "content": "Erroneously added stack trace",
                            "confidence": 0.9,
                            "reason": "adversarial_mock",
                        }
                    ]
                },
                {"llm_calls": 1},
            )

    with MemLocket(tmp_path / "trace_gate.db") as sdk:
        traces = [
            'Traceback (most recent call last):\n  File "worker.py", line 88, in run\n    x = fetch()\nConnectionResetError: reset',
            '错误：数组下标越界\n  在 parse_rows 第 142 行\n  在 load_batch 第 67 行',
            'TypeError: cannot read properties of undefined (reading "map")\n    at renderRows (table.js:204:18)\n    at commitRoot (react-dom.js:1190:7)',
        ]
        for raw_trace in traces:
            assert prefilter_turn(raw_trace).action == "ingest"
            res = sdk.ingest_turn(raw_trace, vault_id="work", llm=_AlwaysAddLLM())
            assert res.status == "success"
            assert res.operations[0].status == "ignored"
            assert res.operations[0].reason == "pure_error_trace_noise"
        assert sdk.db.list_all_memories() == []

        # A durable correction referencing an error must NOT be swallowed.
        durable = "以后一律先给诊断命令再改代码，不要只贴 TypeError:\n  at run (app.js:12:3)"
        res_ok = sdk.ingest_turn(durable, vault_id="work", llm=_AlwaysAddLLM())
        assert res_ok.status == "success"
        assert res_ok.operations[0].status == "executed"
        assert len(sdk.db.list_all_memories()) == 1

    # 3. Conflict recall falls back to recent active same-vault memories even with zero lexical overlap.
    with MemLocket(tmp_path / "conflict_fallback.db") as sdk:
        old_plan = sdk.add("原计划十月去成都分公司驻场半年。", vault_id="life")
        candidates, _ = gather_conflict_candidates(
            sdk,
            "明年一月改去杭州总部，十二月退租。",
            "life",
        )
        assert any(c.memory_id == old_plan.memory_id for c in candidates)

    # 4. import_jsonl rebuilds vector index automatically in Hybrid mode.
    with MemLocket(tmp_path / "jsonl_vec.db", embedder=HashTestEmbedder(dim=256)) as sdk:
        jsonl = "\n".join(
            [
                json.dumps(
                    {
                        "id": "r-1",
                        "vault_id": "work",
                        "memory_type": "procedural",
                        "content": "代码评审先检查并发安全与事务边界。",
                        "entities": ["代码评审"],
                        "aliases": ["review"],
                    },
                    ensure_ascii=False,
                )
            ]
        )
        stats = sdk.import_jsonl(jsonl)
        assert stats["memories"] == 1
        assert sdk.vector_index is not None
        assert len(sdk.vector_index) == 1

    # 5. OpenAICompatLLM doubles max_tokens on truncated non-empty JSON with finish_reason='length'.
    cfg = LLMConfig(api_key="test-key", base_url="https://example.invalid/v1", model="mock-reasoning", max_tokens=512)
    client = OpenAICompatLLM(cfg)
    seen_budgets: list[int] = []

    def _fake_request(request: Any) -> dict[str, Any]:
        payload = json.loads(request.data.decode("utf-8"))
        seen_budgets.append(int(payload["max_tokens"]))
        if len(seen_budgets) == 1:
            return {
                "model": "mock-reasoning",
                "choices": [{"finish_reason": "length", "message": {"content": '{"operations": [{"action": "ADD"'}}],
                "usage": {},
            }
        return {
            "model": "mock-reasoning",
            "choices": [{"finish_reason": "stop", "message": {"content": '{"operations": []}'}}],
            "usage": {},
        }

    client._request_once = _fake_request  # type: ignore[method-assign]
    parsed, meta = client.chat_json("sys", "usr", max_tokens=512)
    assert parsed == {"operations": []}
    assert meta["finish_reason"] == "stop"
    assert seen_budgets == [512, 1024]


def test_v030_zero_bm25_ghost_rank_and_single_channel_tail_pruning(tmp_path: Path) -> None:
    """Zero-BM25 stopword/ghost FTS hits and weak single-channel tails are pruned and audited."""
    from memlocket.core.vector import HashTestEmbedder

    with MemLocket(tmp_path / "ghost_tail.db", embedder=HashTestEmbedder(dim=256)) as sdk:
        sdk.create_vault("life/housing")
        m_lease = sdk.add(
            "The lease term is four years, and the signing appointment is on September 18 at 16:00.",
            vault_id="life/housing",
        )
        m_guarantor = sdk.add(
            "The guarantor packet will include the employer guarantee letter.",
            vault_id="life/housing",
        )
        noise_1 = sdk.add(
            "The electricity account can be transferred online with a meter photograph after move-out.",
            vault_id="life/housing",
        )
        noise_2 = sdk.add(
            "Moving-company quote comparison: blue truck includes two wardrobe boxes.",
            vault_id="life/housing",
        )
        noise_3 = sdk.add(
            "The letting agent inventory PDF includes wall photographs; record the bedroom scuff.",
            vault_id="life/housing",
        )

        pack = sdk.pack(
            "What are the final signing date and term, and which guarantor document was chosen?",
            vault_id="life/housing",
        )
        selected_ids = {item.memory_id for item in pack.l1_items}
        assert {m_lease.memory_id, m_guarantor.memory_id}.issubset(selected_ids)
        assert len(selected_ids) == 2
        excluded_map = {tr.memory_id: tr.reason for tr in pack.report.excluded}
        pruned_noise = [nid for nid in (noise_1.memory_id, noise_2.memory_id, noise_3.memory_id) if excluded_map.get(nid) == "LOW_RELEVANCE"]
        assert len(pruned_noise) >= 2
        for nid in (noise_1.memory_id, noise_2.memory_id, noise_3.memory_id):
            assert nid not in selected_ids
            assert excluded_map.get(nid) in (None, "LOW_RELEVANCE")


def test_v024_anisotropy_vector_denoising_l0_relevant_score_floor_and_multi_replaces(tmp_path: Path) -> None:
    """Verify v0.2.4 anisotropy excess-similarity pruning, l0_mode='relevant', min_l1_score, and multi-replaces import."""
    import numpy as np

    from memlocket.core.vector import Embedder, HashTestEmbedder

    class AnisotropicEmbedder(Embedder):
        """Simulates dense models (e.g. BGE) where unrelated pairs share ~0.45 cosine floor."""

        def __init__(self, dim: int = 256) -> None:
            self._base = HashTestEmbedder(dim=dim)
            self.dim = dim
            self.model_id = "test-anisotropic"
            rng = np.random.default_rng(11)
            common = rng.normal(size=dim).astype(np.float32)
            self._common = common / np.linalg.norm(common)

        def embed(self, texts: list[str]) -> np.ndarray:
            raw = self._base.embed(texts)
            mixed = 0.67 * self._common[None, :] + 0.74 * raw
            norms = np.linalg.norm(mixed, axis=1, keepdims=True)
            return (mixed / np.maximum(norms, 1e-8)).astype(np.float32)

    # 1. Multi-replaces in import_jsonl deprecates every superseded rule atomically.
    jsonl_lines = [
        json.dumps({"id": "r-old-1", "vault_id": "work", "memory_type": "procedural", "is_pinned": True, "content": "旧推进规则：拍板后自主推进。"}, ensure_ascii=False),
        json.dumps({"id": "r-old-2", "vault_id": "work", "memory_type": "procedural", "is_pinned": False, "content": "旧委托规则：确认方案再执行。"}, ensure_ascii=False),
        json.dumps({
            "id": "r-new",
            "vault_id": "work",
            "memory_type": "procedural",
            "is_pinned": True,
            "replaces": ["r-old-1", "r-old-2"],
            "content": "新统一规则：方案拍板后自主推进到完成，关键验收交回委托方。",
            "entities": ["自主推进"],
            "aliases": ["拍板后推进"],
        }, ensure_ascii=False),
        json.dumps({"id": "r-pin-other", "vault_id": "work", "memory_type": "procedural", "is_pinned": True, "content": "视觉规范：深色底与细边框界面风格。", "entities": ["视觉规范"]}, ensure_ascii=False),
        json.dumps({"id": "r-pdf", "vault_id": "work", "memory_type": "procedural", "content": "PDF 解析统一使用 PyMuPDF 库处理文档。", "entities": ["PyMuPDF"], "aliases": ["PDF解析"]}, ensure_ascii=False),
        json.dumps({"id": "r-bg-1", "vault_id": "work", "memory_type": "semantic", "content": "季度财务报销需要提前整理发票与审批单。"}, ensure_ascii=False),
        json.dumps({"id": "r-bg-2", "vault_id": "work", "memory_type": "semantic", "content": "会议室投影仪连接线放在前台抽屉里。"}, ensure_ascii=False),
        json.dumps({"id": "r-bg-3", "vault_id": "work", "memory_type": "semantic", "content": "每周五下午整理实验台耗材库存清单。"}, ensure_ascii=False),
        json.dumps({"id": "r-bg-4", "vault_id": "work", "memory_type": "semantic", "content": "园区班车晚班发车时间为晚上七点半。"}, ensure_ascii=False),
    ]

    with MemLocket(tmp_path / "v024.db", embedder=AnisotropicEmbedder(dim=256)) as sdk:
        stats = sdk.import_jsonl("\n".join(jsonl_lines))
        assert stats["memories"] == 9
        by_reason = {m.write_reason: m for m in sdk.db.list_all_memories()}
        new_mem = by_reason["import:jsonl:r-new"]
        assert new_mem.status == MemoryStatus.ACTIVE
        for old_key in ("import:jsonl:r-old-1", "import:jsonl:r-old-2"):
            assert by_reason[old_key].status == MemoryStatus.DEPRECATED
            assert by_reason[old_key].superseded_by == new_mem.memory_id

        # 2. Anisotropic vector denoising prunes unrelated background docs despite ~0.45 cosine floor.
        pack_pdf = sdk.pack("PDF 解析应该使用 PyMuPDF 吗？", vault_id="work", l0_mode="relevant")
        l1_ids = {m.memory_id for m in pack_pdf.l1_items}
        assert by_reason["import:jsonl:r-pdf"].memory_id in l1_ids
        for bg_key in ("import:jsonl:r-bg-1", "import:jsonl:r-bg-2", "import:jsonl:r-bg-3", "import:jsonl:r-bg-4"):
            assert by_reason[bg_key].memory_id not in l1_ids

        # 3. l0_mode="relevant" excludes unrelated pinned rules with explicit L0_NOT_RELEVANT audit trace.
        l0_ids = {m.memory_id for m in pack_pdf.l0_items}
        assert by_reason["import:jsonl:r-pin-other"].memory_id not in l0_ids
        assert any(
            tr.memory_id == by_reason["import:jsonl:r-pin-other"].memory_id and tr.reason == "L0_NOT_RELEVANT"
            for tr in pack_pdf.report.excluded
        )

        # Default l0_mode="always" preserves backward compatibility (injects all active pinned rules).
        pack_always = sdk.pack("PDF 解析应该使用 PyMuPDF 吗？", vault_id="work")
        assert by_reason["import:jsonl:r-pin-other"].memory_id in {m.memory_id for m in pack_always.l0_items}

        # 4. Optional min_l1_score records SCORE_FLOOR exclusions transparently.
        pack_floor = sdk.pack("PDF 解析应该使用 PyMuPDF 吗？", vault_id="work", min_l1_score=0.99)
        assert pack_floor.l1_items == []
        assert any(tr.reason == "SCORE_FLOOR" for tr in pack_floor.report.excluded)


def test_v025_fastembedder_and_degraded_reason_glass_box_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify v0.2.5 optional FastEmbedder plugin and glass-box degraded_reason auditing."""
    import sys
    import types
    import numpy as np

    from memlocket import FastEmbedder, open_sdk
    from memlocket.core.vector import Embedder, HashTestEmbedder, build_embedder_from_env

    # 1. Mocked fastembed.TextEmbedding: L2-normalized float32 vectors, fastembed: prefix, env factory.
    init_calls: list[dict[str, Any]] = []

    class FakeTextEmbedding:
        def __init__(
            self,
            model_name: str,
            cache_dir: str | None = None,
            threads: int | None = None,
        ) -> None:
            init_calls.append(
                {"model_name": model_name, "cache_dir": cache_dir, "threads": threads}
            )
            self._hasher = HashTestEmbedder(dim=32)

        def embed(self, texts: list[str]):
            raw = self._hasher.embed(texts) * 5.0  # intentionally unnormalized
            for row in raw:
                yield row.astype(np.float64)

    fake_mod = types.ModuleType("fastembed")
    fake_mod.TextEmbedding = FakeTextEmbedding  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fastembed", fake_mod)

    emb = build_embedder_from_env(
        {
            "MEMLOCKET_EMBED_BACKEND": "fastembed",
            "MEMLOCKET_EMBED_CACHE_DIR": str(tmp_path / "cache"),
            "MEMLOCKET_EMBED_THREADS": "2",
        }
    )
    assert isinstance(emb, FastEmbedder)
    assert emb.model_id == "fastembed:BAAI/bge-small-zh-v1.5"
    assert emb.dim == 32
    assert init_calls[-1] == {
        "model_name": "BAAI/bge-small-zh-v1.5",
        "cache_dir": str(tmp_path / "cache"),
        "threads": 2,
    }
    vecs = emb.embed(["本地离线向量测试", "local offline vector test"])
    assert vecs.dtype == np.float32
    assert vecs.shape == (2, 32)
    norms = np.linalg.norm(vecs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    assert emb.embed([]).shape == (0, 32)

    local_emb = build_embedder_from_env(
        {"MEMLOCKET_EMBED_BACKEND": "local", "MEMLOCKET_EMBED_MODEL": "custom/bge-mini"}
    )
    assert isinstance(local_emb, FastEmbedder)
    assert local_emb.model_id == "fastembed:custom/bge-mini"
    assert build_embedder_from_env({"MEMLOCKET_EMBED_BACKEND": "none"}) is None
    assert build_embedder_from_env({"MEMLOCKET_EMBED_BACKEND": "off"}) is None
    assert build_embedder_from_env({}) is None

    # 2. Missing fastembed raises actionable RuntimeError; open_sdk() fails open with degraded_reason.
    monkeypatch.setitem(sys.modules, "fastembed", None)
    with pytest.raises(RuntimeError, match=r"memlocket\[local-vec\]"):
        FastEmbedder()

    monkeypatch.setenv("MEMLOCKET_EMBED_BACKEND", "fastembed")
    monkeypatch.delenv("MEMLOCKET_EMBED_MODEL", raising=False)
    with open_sdk(tmp_path / "fail_open.db") as sdk:
        assert sdk.embedder is None
        assert sdk.embedder_init_error and "embedder_init_failed:RuntimeError" in sdk.embedder_init_error
        sdk.add("Fallback FTS memory stays searchable.", vault_id="work")
        pack = sdk.pack("Fallback FTS memory", vault_id="work")
        assert pack.report.mode == "fts_only_degraded"
        assert pack.report.degraded_reason is not None
        assert "embedder_init_failed:RuntimeError" in pack.report.degraded_reason
        assert "memlocket[local-vec]" in pack.report.degraded_reason
        assert any("Fallback FTS memory" in item.content for item in pack.l1_items)
    monkeypatch.delenv("MEMLOCKET_EMBED_BACKEND", raising=False)

    # 3. Runtime exception during vector search records degraded_reason without silently swallowing it.
    class FlakyQueryEmbedder(Embedder):
        def __init__(self) -> None:
            self._base = HashTestEmbedder(dim=32)
            self.model_id = "flaky-test-32"
            self.dim = 32
            self.fail_now = False

        def embed(self, texts: list[str]) -> np.ndarray:
            if self.fail_now:
                raise RuntimeError("simulated onnx runtime fault")
            return self._base.embed(texts)

    flaky = FlakyQueryEmbedder()
    with MemLocket(tmp_path / "flaky.db", embedder=flaky) as sdk:
        sdk.add("Vector search fault audit verification.", vault_id="work")
        ok_pack = sdk.pack("Vector search fault audit", vault_id="work")
        assert ok_pack.report.mode == "hybrid_rrf"
        assert ok_pack.report.degraded_reason is None

        flaky.fail_now = True
        degraded_pack = sdk.pack("Vector search fault audit", vault_id="work")
        assert degraded_pack.report.mode == "fts_only_degraded"
        assert degraded_pack.report.degraded_reason is not None
        assert degraded_pack.report.degraded_reason.startswith("vector_search_failed:RuntimeError:")
        assert "simulated onnx runtime fault" in degraded_pack.report.degraded_reason

    # 4. Model switch removes stale sidecars, surfaces vector_rebuild_required, and recovers after rebuild_vectors().
    db_switch = tmp_path / "model_switch.db"
    emb_a = HashTestEmbedder(dim=32)
    with MemLocket(db_switch, embedder=emb_a) as sdk_a:
        sdk_a.add("Model switch vector sidecar audit memory.", vault_id="work")
        assert sdk_a.vector_index is not None and len(sdk_a.vector_index) == 1
        assert Path(f"{db_switch}.vec.npy").exists()

    class SecondModelEmbedder(HashTestEmbedder):
        def __init__(self) -> None:
            super().__init__(dim=32)
            self.model_id = "fastembed:BAAI/bge-small-zh-v1.5"

    emb_b = SecondModelEmbedder()
    with MemLocket(db_switch, embedder=emb_b) as sdk_b:
        assert not Path(f"{db_switch}.vec.npy").exists()
        assert sdk_b.vector_index is not None and len(sdk_b.vector_index) == 0
        before_rebuild = sdk_b.pack("Model switch vector sidecar", vault_id="work")
        assert before_rebuild.report.mode == "fts_only_degraded"
        assert before_rebuild.report.degraded_reason is not None
        assert before_rebuild.report.degraded_reason.startswith(
            "vector_rebuild_required:model_mismatch:hash-test-32->fastembed:BAAI/bge-small-zh-v1.5"
        )

        rebuilt = sdk_b.rebuild_vectors()
        assert rebuilt == 1
        after_rebuild = sdk_b.pack("Model switch vector sidecar", vault_id="work")
        assert after_rebuild.report.mode == "hybrid_rrf"
        assert after_rebuild.report.degraded_reason is None


def test_v026_durability_code_gate_blocks_background_add_merge_and_guards_ephemeral(
    tmp_path: Path,
) -> None:
    """Verify v0.2.6 code-level durability gate blocks background ADD/MERGE and protects durable rules."""
    with MemLocket(tmp_path / "wp21.db") as sdk:
        decision = sdk.add(
            "Final deployment uses PostgreSQL 16 with nightly backups at 02:00 UTC.",
            vault_id="work",
        )
        initial_count = len(sdk.db.list_all_memories())
        initial_entities = len(sdk.db.list_all_entities())

        # 1. durability="background" ADD is deterministically blocked with 0 writes and 0 entities.
        bg_add_plan = PlanLLM(
            {
                "operations": [
                    {
                        "action": "ADD",
                        "durability": "background",
                        "content": "The building lobby requires swiping an ID card after 19:00.",
                        "entities": [{"canonical_name": "LobbyCard", "aliases": []}],
                        "confidence": 0.95,
                    }
                ]
            }
        )
        res_bg_add = sdk.ingest_turn(
            "By the way, the building lobby requires swiping an ID card after 19:00.",
            vault_id="work",
            llm=bg_add_plan,
        )
        assert res_bg_add.executed_count == 0
        assert res_bg_add.ignored_count == 1
        assert res_bg_add.operations[0].action == "IGNORE"
        assert res_bg_add.operations[0].reason == "IGNORED_BACKGROUND_NOTE"
        assert len(sdk.db.list_all_memories()) == initial_count
        assert len(sdk.db.list_all_entities()) == initial_entities

        # 2. durability="background" MERGE into an active decision is blocked with 0 content pollution.
        bg_merge_plan = PlanLLM(
            {
                "operations": [
                    {
                        "action": "MERGE",
                        "durability": "background",
                        "target_memory_id": decision.memory_id,
                        "content": "Final deployment uses PostgreSQL 16; also the conference room projector is 16:9.",
                        "confidence": 0.95,
                    }
                ]
            }
        )
        res_bg_merge = sdk.ingest_turn(
            "Also note the conference room projector is 16:9.",
            vault_id="work",
            llm=bg_merge_plan,
        )
        assert res_bg_merge.executed_count == 0
        assert res_bg_merge.ignored_count == 1
        assert res_bg_merge.operations[0].reason == "IGNORED_BACKGROUND_NOTE"
        refreshed = sdk.db.get_memory(decision.memory_id)
        assert refreshed is not None
        assert refreshed.content == decision.content
        assert len(sdk.db.list_all_memories()) == initial_count

        # 3. durability="ephemeral" without ttl_hours gets default TTL and cannot overwrite durable decision.
        eph_update_plan = PlanLLM(
            {
                "operations": [
                    {
                        "action": "UPDATE",
                        "durability": "ephemeral",
                        "target_memory_id": decision.memory_id,
                        "content": "Using SQLite temporarily while testing a local branch.",
                        "confidence": 0.95,
                    }
                ]
            }
        )
        res_eph = sdk.ingest_turn(
            "Using SQLite for a quick local branch check.",
            vault_id="work",
            llm=eph_update_plan,
        )
        assert res_eph.downgraded_count == 1
        assert res_eph.operations[0].reason == "GUARD_SHORT_TERM_NO_OVERWRITE_LONG_TERM"
        assert sdk.db.get_memory(decision.memory_id).status == MemoryStatus.ACTIVE
        eph_item = sdk.db.get_memory(res_eph.operations[0].memory_id)
        assert eph_item is not None and eph_item.ttl_expires_at is not None

        # 4. Backward compatibility: plans omitting durability default to "decision" and execute normally.
        legacy_add_plan = PlanLLM(
            {
                "operations": [
                    {
                        "action": "ADD",
                        "content": "Prefer strict TypeScript mode across all frontend repositories.",
                        "confidence": 0.92,
                    }
                ]
            }
        )
        res_legacy = sdk.ingest_turn(
            "Prefer strict TypeScript mode across all frontend repositories.",
            vault_id="work",
            llm=legacy_add_plan,
        )
        assert res_legacy.executed_count == 1
        assert res_legacy.operations[0].reason == "ADDED"


def test_v027_prefilter_correction_precedence_cron_and_short_option_acks(
    tmp_path: Path,
) -> None:
    """Verify v0.2.7 prefilter: durable correction overrides casual short-term words, cron triggers & 1-char option acks skip."""
    # 1. Explicit durable correction overrides casual "今天/today" so it does not get forced into 24h TTL.
    pf_corr_zh = prefilter_turn("今天排查完故障了，以后一律使用 PostgreSQL 16 作为主库。")
    assert pf_corr_zh.action == "ingest"
    assert pf_corr_zh.correction_hint is True
    assert pf_corr_zh.short_term_hint is False
    assert pf_corr_zh.default_ttl_hours is None

    pf_corr_en = prefilter_turn("Today's benchmark confirmed it: from now on always use WAL mode.")
    assert pf_corr_en.action == "ingest"
    assert pf_corr_en.correction_hint is True
    assert pf_corr_en.short_term_hint is False

    # Pure short-term turn without durable correction still gets short_term_hint=True.
    pf_short = prefilter_turn("今天临时加班，晚上八点再开会。")
    assert pf_short.action == "ingest"
    assert pf_short.short_term_hint is True
    assert pf_short.default_ttl_hours == 24.0

    # End-to-end: durable correction mentioning "今天" supersedes an existing durable rule instead of downgrading.
    with MemLocket(tmp_path / "v027.db") as sdk:
        old = sdk.add("Primary database is SQLite.", vault_id="work")
        plan = PlanLLM(
            {
                "operations": [
                    {
                        "action": "UPDATE",
                        "durability": "decision",
                        "target_memory_id": old.memory_id,
                        "content": "Primary database is PostgreSQL 16.",
                        "confidence": 0.95,
                    }
                ]
            }
        )
        res = sdk.ingest_turn("今天迁移完成了，以后一律改用 PostgreSQL 16。", vault_id="work", llm=plan)
        assert res.executed_count == 1
        assert res.operations[0].reason == "UPDATED"
        assert sdk.db.get_memory(old.memory_id).status == MemoryStatus.DEPRECATED

    # 2. Automated cron / scheduled-task envelopes skip Stage-2 LLM deterministically.
    for trigger in (
        "本次请求是由「每日例行检查」定时任务触发的，请生成今日简报。",
        "[Scheduled Task] Run nightly backup health summary.",
        "[Cron Trigger] Check pending alerts.",
        "<SYSTEM_MESSAGE> Timer fired for background status check.",
    ):
        pf_cron = prefilter_turn(trigger)
        assert pf_cron.action == "skip_noise"
        assert pf_cron.reason == "automated_schedule_trigger"

    # 3. Single-letter option picks and short pure acks skip noise without swallowing real facts.
    for ack in ("A", "B", "c", "1", "不错", "挺好", "继续", "批准"):
        pf_ack = prefilter_turn(ack)
        assert pf_ack.action == "skip_noise", f"expected skip_noise for {ack!r}, got {pf_ack}"
    assert prefilter_turn("选A，准备下单").action == "ingest"









