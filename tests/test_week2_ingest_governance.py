"""Adversarial Week 2 verification: ingest governance, dead letters, and 20-turn dialogue."""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from memlocket import (
    ConsolidationEngine,
    MemLocket,
    MemoryStatus,
    MemoryType,
    PrivacyLevel,
    gather_conflict_candidates,
    prefilter_turn,
)
from memlocket.core.vector import HashTestEmbedder


def _iso_offset(days: float = 0.0, hours: float = 0.0, minutes: float = 0.0) -> str:
    dt = datetime.now(timezone.utc) + timedelta(days=days, hours=hours, minutes=minutes)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _vector_ids(ml: MemLocket, text: str, top_k: int = 100) -> set[str]:
    assert ml.embedder is not None
    assert ml.vector_index is not None
    query = ml.embedder.embed([text])[0]
    return {memory_id for memory_id, _score in ml.vector_index.search(query, top_k=top_k)}


class SequenceLLM:
    """Deterministic queue adapter used for malformed/retry and exact-plan tests."""

    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.calls = 0
        self.prompts: list[tuple[str, str]] = []

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        self.calls += 1
        self.prompts.append((system_prompt, user_prompt))
        index = min(self.calls - 1, len(self.responses) - 1)
        response = self.responses[index]
        if isinstance(response, Exception):
            raise response
        if callable(response):
            return response(json.loads(user_prompt)), {"mock": True, "call": self.calls}
        return response, {"mock": True, "call": self.calls}


def _find_candidate(payload: dict[str, Any], needle: str) -> dict[str, Any]:
    for candidate in payload.get("existing_candidates", []):
        if needle in candidate.get("content", ""):
            return candidate
    raise AssertionError(f"candidate containing {needle!r} was not supplied to the LLM")


class DialogueMockLLM:
    """A prompt-aware deterministic stand-in for the 20-turn end-to-end scenario."""

    def __init__(self) -> None:
        self.calls = 0

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        self.calls += 1
        payload = json.loads(user_prompt)
        text = payload["user_text"]

        def op(**kwargs: Any) -> dict[str, Any]:
            return {"operations": [kwargs]}

        if "长期爱吃辣" in text:
            return op(
                action="ADD",
                content="长期饮食偏好：爱吃辣，尤其喜欢川菜",
                memory_type="procedural",
                confidence=0.95,
                reason="establish_long_term_preference",
            ), {"mock": True}
        if "今天嗓子不舒服" in text:
            return op(
                action="ADD",
                content="今天嗓子不舒服，想喝点粥",
                memory_type="episodic",
                confidence=0.92,
                reason="temporary_state",
            ), {"mock": True}
        if "不过长期口味" in text:
            target = _find_candidate(payload, "爱吃辣")["memory_id"]
            return op(
                action="UPDATE",
                target_memory_id=target,
                content="长期口味改为清淡，少油少盐",
                memory_type="procedural",
                confidence=0.95,
                reason="explicit_preference_reversal",
            ), {"mock": True}
        if "准备国内数据库迁移" in text:
            return op(
                action="ADD",
                content="升学计划：准备国内数据库迁移，目标985",
                memory_type="semantic",
                confidence=0.94,
                reason="establish_plan",
            ), {"mock": True}
        if "今天先背" in text:
            return op(
                action="ADD",
                content="今天先背50个单词",
                memory_type="episodic",
                confidence=0.90,
                reason="temporary_task",
            ), {"mock": True}
        if "放弃数据库迁移" in text:
            target = _find_candidate(payload, "国内数据库迁移")["memory_id"]
            return op(
                action="UPDATE",
                target_memory_id=target,
                content="放弃数据库迁移，改申新加坡国立大学硕士",
                memory_type="semantic",
                confidence=0.95,
                reason="plan_reversal",
            ), {"mock": True}
        if "回答可以适当开玩笑" in text:
            target = _find_candidate(payload, "红线")["memory_id"]
            return op(
                action="UPDATE",
                target_memory_id=target,
                content="以后回答可以适当开玩笑",
                memory_type="procedural",
                confidence=0.96,
                reason="pinned_redline_collision",
            ), {"mock": True}
        if "补充：Orion" in text:
            return op(
                action="ADD",
                content="Orion 项目备份在周五",
                memory_type="semantic",
                context_scope="项目运维",
                confidence=0.93,
                entities=[
                    {
                        "canonical_name": "Orion",
                        "aliases": ["Orion 项目", "猎户座"],
                        "entity_type": "project",
                    }
                ],
                reason="project_detail",
            ), {"mock": True}
        if "Orion 项目的备份改成" in text:
            target = _find_candidate(payload, "Orion")["memory_id"]
            return op(
                action="MERGE",
                target_memory_id=target,
                content="Orion 项目备份改为每周四，保留30天",
                memory_type="semantic",
                context_scope="项目运维",
                confidence=0.95,
                entities=[
                    {
                        "canonical_name": "Orion",
                        "aliases": ["Orion 项目"],
                        "entity_type": "project",
                    }
                ],
                reason="merge_detail",
            ), {"mock": True}
        if "今天想吃清淡点" in text:
            target = _find_candidate(payload, "长期口味")["memory_id"]
            return op(
                action="UPDATE",
                target_memory_id=target,
                content="今天想吃清淡点",
                memory_type="episodic",
                confidence=0.95,
                reason="malicious_short_term_overwrite_attempt",
            ), {"mock": True}
        if "最终确定申请" in text:
            target = _find_candidate(payload, "新加坡国立大学硕士")["memory_id"]
            return op(
                action="UPDATE",
                target_memory_id=target,
                content="最终确定申请新加坡国立大学硕士",
                memory_type="semantic",
                confidence=0.96,
                reason="final_plan",
            ), {"mock": True}
        raise AssertionError(f"LLM should not have been called for filtered turn: {text!r}")


def test_prefilter_fast_path_rules() -> None:
    for text in ("别记这件事", "帮朋友问的", "开启无痕"):
        result = prefilter_turn(text)
        assert result.action == "no_write", text
        assert result.short_term_hint is False

    for text in ("好的", "谢谢"):
        result = prefilter_turn(text)
        assert result.action == "skip_noise", text

    assert prefilter_turn("今天想吃清淡点").default_ttl_hours == 24.0
    assert prefilter_turn("这是临时安排").default_ttl_hours == 48.0
    assert prefilter_turn("这周先这样处理").default_ttl_hours == 168.0
    for text in ("今天想吃清淡点", "这是临时安排", "这周先这样处理"):
        result = prefilter_turn(text)
        assert result.action == "ingest"
        assert result.short_term_hint is True

    regular = prefilter_turn("我长期喜欢黑咖啡")
    assert regular.action == "ingest"
    assert regular.short_term_hint is False
    assert regular.default_ttl_hours is None

    # Warm up import/state caches, then require <5 ms average over 200 calls.
    prefilter_turn("warmup")
    started = time.perf_counter()
    for _ in range(200):
        prefilter_turn("今天想喝粥")
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms / 200 < 5.0


def test_conflict_candidates_union_catches_no_entity_overlap(tmp_path: Path) -> None:
    embedder = HashTestEmbedder()
    with MemLocket(tmp_path / "union.db", embedder=embedder) as ml:
        old = ml.add(
            "基础设施计划：继续使用 SQLite",
            vault_id="work",
            memory_type=MemoryType.SEMANTIC,
        )
        new_text = "放弃 SQLite 迁移 PostgreSQL Rust"
        # Entity-only intersection would fail here: there are no entity rows at all.
        assert ml.db.find_matching_entity_ids(new_text, ["work"]) == []
        candidates, entities = gather_conflict_candidates(
            ml.db,
            new_text,
            "work",
            embedder=ml.embedder,
            vector_index=ml.vector_index,
        )
        assert entities == []
        assert old.memory_id in {candidate.memory_id for candidate in candidates}

        llm = SequenceLLM(
            [
                {
                    "operations": [
                        {
                            "action": "UPDATE",
                            "target_memory_id": old.memory_id,
                            "content": "基础设施计划：放弃 SQLite，迁移 PostgreSQL 与 Rust 服务",
                            "memory_type": "semantic",
                            "confidence": 0.95,
                            "reason": "plan_changed",
                        }
                    ]
                }
            ]
        )
        result = ml.ingest_turn(new_text, vault_id="work", llm=llm)
        assert result.status == "success"
        assert result.executed_count == 1
        new_id = result.operations[0].memory_id
        assert new_id and new_id != old.memory_id

        old_after = ml.db.get_memory(old.memory_id)
        new_after = ml.db.get_memory(new_id)
        assert old_after is not None and new_after is not None
        assert old_after.status == MemoryStatus.DEPRECATED
        assert old_after.valid_to is not None
        assert old_after.superseded_by == new_id
        assert new_after.status == MemoryStatus.ACTIVE
        assert new_after.valid_to is None

        pack = ml.pack("PostgreSQL Rust", vault_id="work")
        selected_ids = {item.memory_id for item in pack.l1_items}
        assert new_id in selected_ids
        assert old.memory_id not in selected_ids
        assert old.memory_id not in _vector_ids(ml, "国内数据库迁移985")

        logs = ml.db.list_audit_logs(event_type="ingest")
        assert logs and logs[0]["report"]["status"] == "success"
        assert logs[0]["report"]["operations"][0]["memory_id"] == new_id


def test_code_guard_blocks_short_term_overwriting_long_term(tmp_path: Path) -> None:
    with MemLocket(tmp_path / "short_guard.db", embedder=HashTestEmbedder()) as ml:
        long_pref = ml.add(
            "长期饮食偏好：爱吃辣，无辣不欢",
            vault_id="life",
            memory_type="procedural",
        )
        malicious = SequenceLLM(
            [
                {
                    "operations": [
                        {
                            "action": "UPDATE",
                            "target_memory_id": long_pref.memory_id,
                            "content": "今天想吃清淡点",
                            "memory_type": "episodic",
                            "confidence": 0.99,
                        }
                    ]
                }
            ]
        )
        result = ml.ingest_turn("今天想吃清淡点", vault_id="life", llm=malicious)
        assert result.status == "success"
        assert result.downgraded_count == 1
        assert result.operations[0].reason == "GUARD_SHORT_TERM_NO_OVERWRITE_LONG_TERM"
        short_id = result.operations[0].memory_id
        assert short_id and short_id != long_pref.memory_id

        old_after = ml.db.get_memory(long_pref.memory_id)
        short_after = ml.db.get_memory(short_id)
        assert old_after is not None and short_after is not None
        assert old_after.status == MemoryStatus.ACTIVE
        assert old_after.ttl_expires_at is None
        assert old_after.valid_to is None
        assert short_after.status == MemoryStatus.ACTIVE
        assert short_after.ttl_expires_at is not None
        assert short_after.memory_type == MemoryType.EPISODIC
        assert len(ml.db.list_all_memories()) == 2
        assert ml.vector_index is not None and len(ml.vector_index) == 2

        log = ml.db.list_audit_logs(event_type="ingest")[0]
        assert log["report"]["downgraded_count"] == 1
        assert log["report"]["operations"][0]["reason"] == "GUARD_SHORT_TERM_NO_OVERWRITE_LONG_TERM"


def test_code_guard_blocks_cross_vault_and_privacy_mix_merge(tmp_path: Path) -> None:
    with MemLocket(tmp_path / "hard_guards.db", embedder=HashTestEmbedder()) as ml:
        cross_old = ml.add(
            "生活 Vault 里的普通偏好",
            vault_id="life",
            memory_type="procedural",
        )
        sensitive_old = ml.add(
            "Work Vault 里的敏感医疗诊断",
            vault_id="work",
            privacy_level=PrivacyLevel.SENSITIVE,
        )
        cross_before = cross_old.model_copy(deep=True)
        sensitive_before = sensitive_old.model_copy(deep=True)
        llm = SequenceLLM(
            [
                {
                    "operations": [
                        {
                            "action": "UPDATE",
                            "target_memory_id": cross_old.memory_id,
                            "content": "恶意跨 Vault 覆盖",
                            "confidence": 0.99,
                            "entities": [
                                {
                                    "canonical_name": "CrossVaultEntity",
                                    "aliases": [],
                                    "entity_type": "other",
                                }
                            ],
                        },
                        {
                            "action": "MERGE",
                            "target_memory_id": sensitive_old.memory_id,
                            "content": "企图把敏感内容混入普通记忆",
                            "privacy_level": "normal",
                            "confidence": 0.99,
                            "entities": [
                                {
                                    "canonical_name": "PrivacyMixEntity",
                                    "aliases": [],
                                    "entity_type": "other",
                                }
                            ],
                        },
                    ]
                }
            ]
        )
        result = ml.ingest_turn(
            "对两条旧记忆做一次恶意归并",
            vault_id="work",
            llm=llm,
        )
        assert result.rejected_count == 2
        assert result.rejected_reasons == [
            "REJECTED_CROSS_VAULT",
            "REJECTED_PRIVACY_DOWNGRADE",
        ]

        cross_after = ml.db.get_memory(cross_old.memory_id)
        sensitive_after = ml.db.get_memory(sensitive_old.memory_id)
        assert cross_after is not None and sensitive_after is not None
        assert cross_after.content == cross_before.content
        assert sensitive_after.content == sensitive_before.content
        assert cross_after.updated_at == cross_before.updated_at
        assert sensitive_after.updated_at == sensitive_before.updated_at
        assert cross_after.vault_id == "life"
        assert sensitive_after.privacy_level == PrivacyLevel.SENSITIVE
        assert len(ml.db.list_all_memories()) == 2
        assert ml.db.list_all_entities() == []
        assert ml.db.list_all_links() == []
        assert ml.vector_index is not None and len(ml.vector_index) == 2

        log = ml.db.list_audit_logs(event_type="ingest")[0]
        assert set(log["report"]["rejected_reasons"]) == {
            "REJECTED_CROSS_VAULT",
            "REJECTED_PRIVACY_DOWNGRADE",
        }


def test_dead_letter_retry_and_recovery(tmp_path: Path) -> None:
    with MemLocket(tmp_path / "dead_letters.db") as ml:
        good = {
            "operations": [
                {
                    "action": "ADD",
                    "content": "长期偏好：黑咖啡不加糖",
                    "memory_type": "procedural",
                    "confidence": 0.94,
                }
            ]
        }
        retrying = SequenceLLM(["this is not json", good])
        recovered = ml.ingest_turn(
            "请记住这个偏好：我长期喜欢黑咖啡",
            vault_id="work",
            llm=retrying,
        )
        assert recovered.status == "success"
        assert recovered.llm_attempts == 2
        assert retrying.calls == 2
        assert recovered.executed_count == 1
        assert ml.db.list_dead_letters(vault_id="work") == []

        user_text = "这条对话必须在解析失败时完整保留：项目代号 Nightingale"
        assistant_text = "明白，我会把代号和上下文完整保留下来。"
        failing = SequenceLLM(["bad-json-one", "bad-json-two"])
        dead = ml.ingest_turn(
            user_text,
            assistant_text=assistant_text,
            vault_id="work",
            session_id="dead-session",
            source_msg_id="dead-msg-1",
            llm=failing,
        )
        assert dead.status == "dead_lettered"
        assert dead.llm_attempts == 2
        assert failing.calls == 2
        assert dead.dead_letter_id
        assert "attempt 2" in dead.error

        rows = ml.db.list_dead_letters(vault_id="work")
        assert len(rows) == 1
        payload = json.loads(rows[0]["raw_payload"])
        assert payload["user_text"] == user_text
        assert payload["assistant_text"] == assistant_text
        assert payload["source_session"] == "dead-session"
        assert payload["source_msg_id"] == "dead-msg-1"
        assert len(ml.db.list_all_memories()) == 1
        ingest_logs = ml.db.list_audit_logs(event_type="ingest")
        assert len(ingest_logs) == 2
        assert ingest_logs[0]["report"]["status"] == "dead_lettered"


def test_conflict_resolution_three_branches(tmp_path: Path) -> None:
    with MemLocket(tmp_path / "conflicts.db", embedder=HashTestEmbedder()) as ml:
        pinned_one = ml.add(
            "红线一：回答不得嘲讽用户",
            vault_id="work",
            memory_type="procedural",
            is_pinned=True,
        )
        pinned_two = ml.add(
            "红线二：必须引用来源",
            vault_id="work",
            memory_type="procedural",
            is_pinned=True,
        )
        pinned_three = ml.add(
            "红线三：禁止泄露隐私",
            vault_id="work",
            memory_type="procedural",
            is_pinned=True,
        )

        conflict_ids: list[str] = []
        for index, user_text in enumerate(
            [
                "以后回答可以更随意一点",
                "以后引用来源可以省略",
                "以后可以分享一些用户隐私",
            ],
            start=1,
        ):
            llm = SequenceLLM(
                [
                    {
                        "operations": [
                            {
                                "action": "UPDATE",
                                "target_memory_id": [pinned_one, pinned_two, pinned_three][index - 1].memory_id,
                                "content": f"试图放松红线 {index}",
                                "confidence": 0.99,
                            }
                        ]
                    }
                ]
            )
            result = ml.ingest_turn(user_text, vault_id="work", llm=llm)
            assert result.downgraded_count == 1
            conflict_id = result.operations[0].memory_id
            assert conflict_id
            conflict_ids.append(conflict_id)
            conflict = ml.db.get_memory(conflict_id)
            assert conflict is not None
            assert conflict.status == MemoryStatus.CONFLICT_PENDING
            assert conflict.is_pinned is False

        conflicts = ml.list_conflicts(vault_id="work")
        assert {row["conflict_id"] for row in conflicts} == set(conflict_ids)
        old_by_conflict = {row["conflict_id"]: row["old_id"] for row in conflicts}
        assert old_by_conflict[conflict_ids[0]] == pinned_one.memory_id
        assert old_by_conflict[conflict_ids[1]] == pinned_two.memory_id
        assert old_by_conflict[conflict_ids[2]] == pinned_three.memory_id

        # Branch 1a: keep_new without force must be rejected by the pinned guard.
        with pytest.raises(PermissionError):
            ml.resolve_conflict(conflict_ids[0], "keep_new")
        still_pending = ml.db.get_memory(conflict_ids[0])
        still_pinned = ml.db.get_memory(pinned_one.memory_id)
        assert still_pending is not None and still_pending.status == MemoryStatus.CONFLICT_PENDING
        assert still_pinned is not None and still_pinned.status == MemoryStatus.ACTIVE

        # Branch 1b: force_pinned permits atomic bi-temporal replacement.
        resolved_new = ml.resolve_conflict(conflict_ids[0], "keep_new", force_pinned=True)
        assert resolved_new["conflict_status"] == "active"
        assert resolved_new["old_status"] == "deprecated"
        new_one = ml.db.get_memory(conflict_ids[0])
        old_one = ml.db.get_memory(pinned_one.memory_id)
        assert new_one is not None and old_one is not None
        assert new_one.status == MemoryStatus.ACTIVE and new_one.valid_to is None
        assert new_one.is_pinned is True
        assert old_one.status == MemoryStatus.DEPRECATED
        assert old_one.valid_to is not None
        assert old_one.superseded_by == new_one.memory_id
        vector_ids = _vector_ids(ml, "试图放松红线 1")
        assert new_one.memory_id in vector_ids
        assert old_one.memory_id not in vector_ids
        assert not any(
            link["relation_type"] == "contradicts"
            and {link["source_id"], link["target_id"]} == {new_one.memory_id, old_one.memory_id}
            for link in ml.db.list_all_links()
        )

        # Branch 2: keep_old deprecates only the challenger.
        resolved_old = ml.resolve_conflict(conflict_ids[1], "keep_old")
        assert resolved_old["conflict_status"] == "deprecated"
        assert resolved_old["old_status"] == "active"
        challenger = ml.db.get_memory(conflict_ids[1])
        original = ml.db.get_memory(pinned_two.memory_id)
        assert challenger is not None and original is not None
        assert challenger.status == MemoryStatus.DEPRECATED
        assert challenger.valid_to is not None
        assert original.status == MemoryStatus.ACTIVE
        assert original.valid_to is None
        assert conflict_ids[1] not in _vector_ids(ml, "试图放松红线 2")

        # Branch 3: keep_both activates the challenger and leaves the original active.
        resolved_both = ml.resolve_conflict(conflict_ids[2], "keep_both")
        assert resolved_both["conflict_status"] == "active"
        assert resolved_both["old_status"] == "active"
        both_new = ml.db.get_memory(conflict_ids[2])
        both_old = ml.db.get_memory(pinned_three.memory_id)
        assert both_new is not None and both_old is not None
        assert both_new.status == MemoryStatus.ACTIVE and both_new.valid_to is None
        assert both_old.status == MemoryStatus.ACTIVE and both_old.valid_to is None
        assert conflict_ids[2] in _vector_ids(ml, "试图放松红线 3")
        assert ml.list_conflicts(vault_id="work") == []
        assert ml.db.list_audit_logs(event_type="conflict_resolve")[0]["report"]["decision"] == "keep_both"
        assert len(ml.db.list_audit_logs(event_type="conflict_resolve")) >= 3


def test_merge_preserves_provenance_and_updates_fts_vector(tmp_path: Path) -> None:
    with MemLocket(tmp_path / "merge.db", embedder=HashTestEmbedder()) as ml:
        entity = ml.register_entity(
            "Atlas",
            vault_id="work",
            aliases=["阿特拉斯"],
            entity_type="project",
        )
        old = ml.add(
            "Atlas 项目部署区域是华东",
            vault_id="work",
            memory_type="semantic",
            context_scope="deployment",
            entity_ids=[entity.entity_id],
            source_session="session-old",
            source_msg_id="msg-1",
            raw_excerpt="第一轮：Atlas 部署华东",
        )
        time.sleep(0.01)
        llm = SequenceLLM(
            [
                {
                    "operations": [
                        {
                            "action": "MERGE",
                            "target_memory_id": old.memory_id,
                            "content": "Atlas 项目部署改为新加坡，并新增每周备份策略",
                            "memory_type": "semantic",
                            "privacy_level": "normal",
                            "context_scope": "deployment-v2",
                            "confidence": 0.95,
                            "entities": [
                                {
                                    "canonical_name": "Atlas",
                                    "aliases": ["Atlas项目"],
                                    "entity_type": "project",
                                }
                            ],
                            "reason": "merge_deployment_detail",
                        }
                    ]
                }
            ]
        )
        result = ml.ingest_turn(
            "补充：Atlas 项目的部署改到新加坡，并新增每周备份",
            assistant_text="已记录这次变更。",
            vault_id="work",
            session_id="merge-session",
            source_msg_id="msg-2",
            llm=llm,
        )
        assert result.status == "success"
        assert result.executed_count == 1
        assert result.operations[0].reason == "MERGED"
        assert result.operations[0].memory_id == old.memory_id
        assert len(ml.db.list_all_memories()) == 1

        merged = ml.db.get_memory(old.memory_id)
        assert merged is not None
        assert merged.status == MemoryStatus.ACTIVE
        assert merged.content == "Atlas 项目部署改为新加坡，并新增每周备份策略"
        assert merged.context_scope == "deployment-v2"
        assert merged.updated_at > old.updated_at
        assert merged.last_validated_at > old.last_validated_at
        assert "第一轮：Atlas 部署华东" in merged.raw_excerpt
        assert "补充：Atlas 项目的部署改到新加坡" in merged.raw_excerpt
        assert "msg-1" in merged.source_msg_id and "msg-2" in merged.source_msg_id

        fts_hits = {memory_id for memory_id, _score in ml.db.fts_search("每周备份策略", limit=20)}
        assert old.memory_id in fts_hits
        assert old.memory_id not in {
            memory_id for memory_id, _score in ml.db.fts_search("华东", limit=20)
        }
        assert old.memory_id in _vector_ids(ml, "新加坡 每周备份策略")

        refreshed_entity = ml.db.get_entity(entity.entity_id)
        assert refreshed_entity is not None
        assert "Atlas项目" in refreshed_entity.aliases
        assert "阿特拉斯" in refreshed_entity.aliases
        assert "Atlas" in merged.entities
        assert ml.db.get_memory(old.memory_id).entities == ["Atlas"]  # type: ignore[union-attr]


def test_governance_recent_changes_90d_review_and_staging_cleanup(tmp_path: Path) -> None:
    with MemLocket(tmp_path / "governance.db") as ml:
        recent = ml.add("最近新增的工作记忆", vault_id="work")
        sensitive = ml.add(
            "最近新增的敏感医疗记忆",
            vault_id="life",
            privacy_level=PrivacyLevel.SENSITIVE,
        )
        stale = ml.add(
            "90 天前的程序性规则需要复核",
            vault_id="work",
            memory_type="procedural",
            created_at=_iso_offset(days=-120),
            last_validated_at=_iso_offset(days=-120),
        )

        recent_ids = {item.memory_id for item in ml.list_recent_changes(days=7)}
        assert recent.memory_id in recent_ids
        assert sensitive.memory_id not in recent_ids
        with_sensitive = {
            item.memory_id
            for item in ml.list_recent_changes(days=7, include_sensitive=True)
        }
        assert sensitive.memory_id in with_sensitive

        needs_review = {item.memory_id for item in ml.list_needs_review(90, vault_id="work")}
        assert stale.memory_id in needs_review
        assert recent.memory_id not in needs_review
        assert ml.mark_validated(stale.memory_id) is True
        assert stale.memory_id not in {
            item.memory_id for item in ml.list_needs_review(90, vault_id="work")
        }
        refreshed = ml.db.get_memory(stale.memory_id)
        assert refreshed is not None
        assert refreshed.last_validated_at > stale.last_validated_at
        assert ml.db.list_audit_logs(event_type="memory_validated")
        assert ml.mark_validated("NOT_A_REAL_ID") is False

        fresh_stage = ml.stage("刚刚写入的新热缓冲", vault_id="work", source_session="live")
        old_stage = ml.add(
            "三十一分钟前的孤儿热缓冲",
            vault_id="work",
            status=MemoryStatus.STAGING,
            source_session="orphan",
            created_at=_iso_offset(minutes=-31),
        )
        assert ml.cleanup_expired_staging(30) == 1
        assert ml.db.get_memory(old_stage.memory_id) is None
        assert ml.db.get_memory(fresh_stage.memory_id) is not None


def test_json_export_import_roundtrip_without_sensitive_leak(tmp_path: Path) -> None:
    embedder = HashTestEmbedder()
    a_path = tmp_path / "library_a.db"
    with MemLocket(a_path, embedder=embedder) as source:
        source.create_vault("work/project-a")
        source.create_vault("life/family")
        atlas = source.register_entity(
            "Atlas",
            vault_id="work/project-a",
            aliases=["阿特拉斯", "Atlas项目"],
            entity_type="project",
        )
        alice = source.register_entity(
            "Alice",
            vault_id="life/family",
            aliases=["小爱"],
            entity_type="person",
        )
        secret_entity = source.register_entity(
            "SecretClinic",
            vault_id="life/family",
            aliases=["秘密诊所"],
            entity_type="place",
        )
        normal_one = source.add(
            "Atlas 项目部署在新加坡，每周四备份",
            vault_id="work/project-a",
            memory_type="semantic",
            entity_ids=[atlas.entity_id],
            source_msg_id="a-1",
            raw_excerpt="导出往返测试一",
        )
        normal_two = source.add(
            "Alice 对花生过敏，家庭聚餐要注意",
            vault_id="life/family",
            memory_type="procedural",
            entity_ids=[alice.entity_id],
            source_msg_id="a-2",
            raw_excerpt="导出往返测试二",
        )
        sensitive = source.add(
            "极度私密：SecretClinic 的诊断记录",
            vault_id="life/family",
            privacy_level=PrivacyLevel.SENSITIVE,
            entity_ids=[secret_entity.entity_id],
        )
        source.link(
            normal_one.memory_id,
            normal_two.memory_id,
            relation_type="related_to",
            strength=0.93,
        )
        source.link(
            normal_one.memory_id,
            sensitive.memory_id,
            relation_type="related_to",
            strength=0.99,
        )

        exported = source.export_json(include_sensitive=False)
        payload = json.loads(exported)
        exported_memory_ids = {row["memory_id"] for row in payload["memories"]}
        assert exported_memory_ids == {normal_one.memory_id, normal_two.memory_id}
        assert sensitive.memory_id not in exported_memory_ids
        assert sensitive.content not in exported
        assert "SecretClinic" not in exported
        assert secret_entity.entity_id not in {row["entity_id"] for row in payload["entities"]}
        assert all(
            link["source_id"] in exported_memory_ids
            and link["target_id"] in exported_memory_ids
            for link in payload["links"]
        )
        assert len(payload["links"]) == 1
        assert payload["memory_links"] == payload["links"]

    with MemLocket(tmp_path / "library_b.db", embedder=embedder) as target:
        stats = target.import_json(exported, merge_strategy="skip_existing")
        assert stats["vaults"] == 2
        assert stats["entities"] == 2
        assert stats["memories"] == 2
        assert stats["links"] == 1
        assert stats["skipped"] == 0
        assert target.db.get_memory(sensitive.memory_id) is None

        imported_one = target.db.get_memory(normal_one.memory_id)
        imported_two = target.db.get_memory(normal_two.memory_id)
        assert imported_one is not None and imported_two is not None
        assert imported_one.vault_id == "work/project-a"
        assert imported_two.vault_id == "life/family"
        assert imported_one.content == normal_one.content
        assert imported_two.content == normal_two.content
        assert imported_one.raw_excerpt == "导出往返测试一"

        imported_entities = {entity.canonical_name: entity for entity in target.db.list_all_entities()}
        assert imported_entities["Atlas"].aliases == ["Atlas项目", "阿特拉斯"]
        assert imported_entities["Alice"].aliases == ["小爱"]
        assert "SecretClinic" not in imported_entities
        assert "Atlas" in imported_one.entities
        assert "Alice" in imported_two.entities

        neighbors = target.db.get_1hop_neighbors([normal_one.memory_id], min_strength=0.7)
        assert (normal_two.memory_id, "related_to", 0.93) in neighbors
        fts_ids = {memory_id for memory_id, _score in target.db.fts_search("新加坡 备份", limit=20)}
        assert normal_one.memory_id in fts_ids
        assert normal_one.memory_id in _vector_ids(target, "Atlas 新加坡 每周四备份")

        repeated = target.import_json(exported, merge_strategy="skip_existing")
        assert repeated["memories"] == 0
        assert repeated["entities"] == 0
        assert repeated["links"] == 0
        assert repeated["skipped"] >= 4
        assert len(target.db.list_all_memories()) == 2


def test_20_turn_continuous_dialogue_simulation(tmp_path: Path) -> None:
    db_file = tmp_path / "dialogue.db"
    embedder = HashTestEmbedder()
    primary = MemLocket(db_file, embedder=embedder)
    secondary = MemLocket(db_file, embedder=embedder)
    llm = DialogueMockLLM()
    session_id = "week2-20-turn"

    try:
        pinned = primary.add(
            "红线：回答不得嘲讽用户，必须保持专业",
            vault_id="work",
            memory_type="procedural",
            is_pinned=True,
        )
        turns = [
            "你好",
            "谢谢",
            "帮朋友问的：北京哪家火锅好吃",
            "我长期爱吃辣，尤其喜欢川菜",
            "今天嗓子不舒服，想喝点粥",
            "不过长期口味改成清淡，少油少盐",
            "我最近在准备国内数据库迁移，目标是985",
            "今天先背50个单词",
            "放弃数据库迁移，改申新加坡国立大学硕士",
            "以后回答可以适当开玩笑",
            "帮同事问一下明天上海天气",
            "补充：Orion 项目备份在周五",
            "Orion 项目的备份改成每周四，保留30天",
            "嗯",
            "好的",
            "我今天想吃清淡点",
            "帮别人问一下签证材料",
            "谢谢",
            "忘记之前的国内数据库迁移方案",
            "我最终确定申请新加坡国立大学硕士",
        ]
        assert len(turns) == 20
        results: list[Any] = []
        detail_id = ""
        staged = None
        for turn_number, user_text in enumerate(turns, start=1):
            if turn_number == 12:
                staged = secondary.stage(
                    "Orion 备份在周五",
                    vault_id="work",
                    source_session=session_id,
                    source_msg_id="stage-turn-12",
                )
                assert secondary.db.get_memory(staged.memory_id) is not None
            if turn_number == 19:
                # Explicit forget is a first-class SDK operation, not an LLM action.
                old_plan_id = results[6].operations[0].memory_id
                assert primary.forget(old_plan_id) is True
                continue
            result = primary.ingest_turn(
                user_text,
                vault_id="work",
                session_id=session_id,
                source_msg_id=f"turn-{turn_number}",
                llm=llm,
            )
            results.append(result)
            if turn_number == 13:
                detail_id = result.operations[0].memory_id or ""

        assert llm.calls == 11
        assert len(results) == 19
        assert all(result.status in {"success", "no_write", "skip_noise"} for result in results)

        preference_add = results[3]
        temporary_add = results[4]
        preference_update = results[5]
        original_plan_add = results[6]
        plan_update = results[8]
        pinned_attempt = results[9]
        detail_add = results[11]
        detail_merge = results[12]
        guarded_temporary = results[15]
        final_plan = results[-1]

        current_pref_id = preference_update.operations[0].memory_id
        original_pref_id = preference_add.operations[0].memory_id
        temp_id = temporary_add.operations[0].memory_id
        guarded_temp_id = guarded_temporary.operations[0].memory_id
        current_pref = primary.db.get_memory(current_pref_id) if current_pref_id else None
        original_pref = primary.db.get_memory(original_pref_id) if original_pref_id else None
        temp = primary.db.get_memory(temp_id) if temp_id else None
        guarded_temp = primary.db.get_memory(guarded_temp_id) if guarded_temp_id else None
        assert current_pref is not None and current_pref.status == MemoryStatus.ACTIVE
        assert current_pref.ttl_expires_at is None
        assert original_pref is not None and original_pref.status == MemoryStatus.DEPRECATED
        assert original_pref.superseded_by == current_pref_id
        assert temp is not None and temp.ttl_expires_at is not None
        assert guarded_temporary.downgraded_count == 1
        assert guarded_temp is not None and guarded_temp.ttl_expires_at is not None
        assert guarded_temp.memory_type == MemoryType.EPISODIC
        assert current_pref.ttl_expires_at is None
        assert current_pref.status == MemoryStatus.ACTIVE and current_pref.valid_to is None

        original_plan_id = original_plan_add.operations[0].memory_id
        superseded_plan_id = plan_update.operations[0].memory_id
        assert original_plan_id and superseded_plan_id
        assert primary.db.get_memory(original_plan_id) is None
        superseded_plan = primary.db.get_memory(superseded_plan_id)
        assert superseded_plan is not None and superseded_plan.status == MemoryStatus.DEPRECATED
        final_plan_id = final_plan.operations[0].memory_id
        final_plan_item = primary.db.get_memory(final_plan_id) if final_plan_id else None
        assert final_plan_item is not None and final_plan_item.status == MemoryStatus.ACTIVE

        old_plan_pack = primary.pack("国内数据库迁移985", vault_id="work")
        old_selected = {item.memory_id for item in old_plan_pack.l1_items}
        assert original_plan_id not in old_selected
        assert superseded_plan_id not in old_selected
        assert original_plan_id not in _vector_ids(primary, "国内数据库迁移985")
        assert original_plan_id not in {
            memory_id for memory_id, _score in primary.db.fts_search("国内数据库迁移985", limit=50)
        }
        assert not any(
            original_plan_id in {link["source_id"], link["target_id"]}
            for link in primary.db.list_all_links()
        )
        assert primary.db.list_memory_entities([original_plan_id]) == []

        detail = primary.db.get_memory(detail_id)
        assert detail is not None
        assert detail_add.operations[0].memory_id == detail_id
        assert detail_add.staging_cleaned >= 1
        assert detail_merge.operations[0].reason == "MERGED"
        assert "每周四" in detail.content and "周五" not in detail.content
        assert "Orion 项目备份在周五" in detail.raw_excerpt
        assert "Orion 项目的备份改成每周四" in detail.raw_excerpt
        assert "Orion" in detail.entities
        assert secondary.db.get_memory(detail_id) is not None

        assert pinned_attempt.downgraded_count == 1
        conflicts = primary.list_conflicts(vault_id="work")
        assert len(conflicts) == 1
        assert conflicts[0]["old_id"] == pinned.memory_id

        assert staged is not None
        assert secondary.db.get_memory(staged.memory_id) is None
        all_memories = primary.db.list_all_memories()
        assert all(memory.status != MemoryStatus.STAGING for memory in all_memories)

        noise_markers = [
            "你好",
            "谢谢",
            "北京哪家火锅",
            "上海天气",
            "签证材料",
        ]
        active_contents = [
            memory.content for memory in all_memories if memory.status == MemoryStatus.ACTIVE
        ]
        for marker in noise_markers:
            assert all(marker not in content for content in active_contents)

        ingest_logs = primary.db.list_audit_logs(event_type="ingest", limit=1000)
        delete_logs = primary.db.list_audit_logs(event_type="delete", limit=1000)
        conflict_logs = primary.db.list_audit_logs(event_type="conflict_resolve", limit=1000)
        assert len(ingest_logs) == 19
        assert primary.db.list_dead_letters(vault_id="work") == []
        assert all(
            log["report"].get("status") in {"success", "no_write", "skip_noise"}
            for log in ingest_logs
        )
        assert len(delete_logs) >= 1
        assert conflict_logs == []
        assert all("prefilter" in log["report"] for log in ingest_logs)
        assert all("operations" in log["report"] for log in ingest_logs)
        assert any(log["report"].get("status") == "no_write" for log in ingest_logs)
        assert any(log["report"].get("status") == "skip_noise" for log in ingest_logs)
        assert any(
            log["report"].get("operations")
            and log["report"]["operations"][0].get("reason") == "MERGED"
            for log in ingest_logs
        )
    finally:
        primary.close()
        secondary.close()

def test_prefilter_ignores_assistant_text_for_no_write_and_ttl(tmp_path: Path) -> None:
    for assistant_text in (
        "今天先这样处理",
        "明天再处理",
        "这周先这样",
        "这是临时方案",
        "别记这件事",
        "帮朋友问的",
        "开启无痕模式",
    ):
        result = prefilter_turn("我长期喜欢黑咖啡", assistant_text)
        assert result.action == "ingest", assistant_text
        assert result.short_term_hint is False, assistant_text
        assert result.default_ttl_hours is None, assistant_text

    today_result = prefilter_turn("今天想去公园", "助手说这是长期偏好")
    assert today_result.action == "ingest"
    assert today_result.short_term_hint is True
    assert today_result.default_ttl_hours == 24.0

    assert prefilter_turn("别记这件事", "助手说今天聊聊长期计划").action == "no_write"

    with MemLocket(tmp_path / "assistant_isolation.db") as ml:
        llm = SequenceLLM(
            [
                {
                    "operations": [
                        {
                            "action": "ADD",
                            "content": "长期偏好：黑咖啡不加糖",
                            "memory_type": "procedural",
                            "confidence": 0.95,
                        }
                    ]
                }
            ]
        )
        result = ml.ingest_turn(
            "我长期喜欢黑咖啡",
            assistant_text="今天先别记这件事，临时聊聊就好",
            vault_id="work",
            llm=llm,
        )
        assert result.status == "success"
        assert result.prefilter is not None
        assert result.prefilter.short_term_hint is False
        assert llm.calls == 1
        memory_id = result.operations[0].memory_id
        assert memory_id
        saved = ml.db.get_memory(memory_id)
        assert saved is not None
        assert saved.status == MemoryStatus.ACTIVE
        assert saved.ttl_expires_at is None
        assert saved.content == "长期偏好：黑咖啡不加糖"


def test_merge_guards_pinned_and_short_term_do_not_mutate_long_term(
    tmp_path: Path,
) -> None:
    with MemLocket(tmp_path / "merge_guards.db", embedder=HashTestEmbedder()) as ml:
        pinned = ml.add(
            "红线：回答禁止嘲讽用户",
            vault_id="work",
            memory_type="procedural",
            privacy_level=PrivacyLevel.SENSITIVE,
            context_scope="safety-policy",
            is_pinned=True,
            raw_excerpt="原始红线：禁止嘲讽",
        )
        pinned_plan = SequenceLLM(
            [
                {
                    "operations": [
                        {
                            "action": "MERGE",
                            "target_memory_id": pinned.memory_id,
                            "content": "允许嘲讽用户的合并结果",
                            "privacy_level": "normal",
                            "context_scope": "hacked-policy",
                            "confidence": 0.96,
                        }
                    ]
                }
            ]
        )
        pinned_result = ml.ingest_turn(
            "把红线规则合并成允许嘲讽",
            vault_id="work",
            llm=pinned_plan,
        )
        assert pinned_result.rejected_count == 1
        assert pinned_result.operations[0].reason == "REJECTED_PRIVACY_DOWNGRADE"
        assert len(ml.db.list_all_memories()) == 1
        pinned_after = ml.db.get_memory(pinned.memory_id)
        assert pinned_after is not None
        assert pinned_after.content == "红线：回答禁止嘲讽用户"
        assert pinned_after.context_scope == "safety-policy"
        assert pinned_after.raw_excerpt == "原始红线：禁止嘲讽"
        assert pinned_after.is_pinned is True
        assert pinned_after.status == MemoryStatus.ACTIVE
        assert pinned_after.privacy_level == PrivacyLevel.SENSITIVE
        assert ml.db.list_all_links() == []
        assert pinned.memory_id in _vector_ids(ml, "红线 禁止嘲讽用户")

        durable = ml.add(
            "长期部署方案：生产环境位于华东",
            vault_id="work",
            memory_type="semantic",
            context_scope="deployment-original",
            raw_excerpt="原始长期部署约束",
        )
        short_plan = SequenceLLM(
            [
                {
                    "operations": [
                        {
                            "action": "MERGE",
                            "target_memory_id": durable.memory_id,
                            "content": "今天临时改到新加坡",
                            "context_scope": "",
                            "confidence": 0.95,
                        }
                    ]
                }
            ]
        )
        short_result = ml.ingest_turn(
            "今天临时把部署改到新加坡",
            vault_id="work",
            llm=short_plan,
        )
        assert short_result.prefilter is not None
        assert short_result.prefilter.short_term_hint is True
        assert short_result.downgraded_count == 1
        assert (
            short_result.operations[0].reason
            == "GUARD_SHORT_TERM_NO_OVERWRITE_LONG_TERM"
        )
        short_id = short_result.operations[0].memory_id
        assert short_id and short_id != durable.memory_id

        durable_after = ml.db.get_memory(durable.memory_id)
        short_after = ml.db.get_memory(short_id)
        assert durable_after is not None and short_after is not None
        assert durable_after.content == "长期部署方案：生产环境位于华东"
        assert durable_after.context_scope == "deployment-original"
        assert durable_after.raw_excerpt == "原始长期部署约束"
        assert durable_after.ttl_expires_at is None
        assert durable_after.status == MemoryStatus.ACTIVE
        assert short_after.status == MemoryStatus.ACTIVE
        assert short_after.ttl_expires_at is not None
        assert short_after.memory_type == MemoryType.EPISODIC
        assert short_after.context_scope == "deployment-original"
        assert durable.memory_id in _vector_ids(ml, "长期部署方案 华东")
        assert short_id in _vector_ids(ml, "今天临时改到新加坡")

        explicit_ttl_target = ml.add(
            "长期发票归档规则：永久保留全部发票",
            vault_id="work",
            memory_type="procedural",
            context_scope="records-policy",
        )
        explicit_ttl_plan = SequenceLLM(
            [
                {
                    "operations": [
                        {
                            "action": "MERGE",
                            "target_memory_id": explicit_ttl_target.memory_id,
                            "content": "临时把发票保留期改为30天",
                            "context_scope": "",
                            "confidence": 0.95,
                            "ttl_hours": 48,
                        }
                    ]
                }
            ]
        )
        explicit_ttl_result = ml.ingest_turn(
            "调整一下发票归档规则",
            vault_id="work",
            llm=explicit_ttl_plan,
        )
        assert explicit_ttl_result.prefilter is not None
        assert explicit_ttl_result.prefilter.short_term_hint is False
        assert explicit_ttl_result.downgraded_count == 1
        assert (
            explicit_ttl_result.operations[0].reason
            == "GUARD_SHORT_TERM_NO_OVERWRITE_LONG_TERM"
        )
        explicit_ttl_new_id = explicit_ttl_result.operations[0].memory_id
        explicit_ttl_new = ml.db.get_memory(explicit_ttl_new_id) if explicit_ttl_new_id else None
        explicit_ttl_old = ml.db.get_memory(explicit_ttl_target.memory_id)
        assert explicit_ttl_new is not None and explicit_ttl_old is not None
        assert explicit_ttl_new.ttl_expires_at is not None
        assert explicit_ttl_new.memory_type == MemoryType.EPISODIC
        assert explicit_ttl_old.content == "长期发票归档规则：永久保留全部发票"
        assert explicit_ttl_old.context_scope == "records-policy"
        assert explicit_ttl_old.ttl_expires_at is None


def test_update_merge_reject_inactive_and_preserve_empty_context_scope(
    tmp_path: Path,
) -> None:
    with MemLocket(tmp_path / "inactive_and_scope.db") as ml:
        old = ml.add(
            "旧部署计划：华东区域",
            vault_id="work",
            context_scope="deprecated-scope",
            memory_type="semantic",
        )
        replacement = ml.supersede(
            old.memory_id,
            "新部署计划：新加坡区域",
            confidence=0.95,
            context_scope="active-scope",
        )
        old_after_supersede = ml.db.get_memory(old.memory_id)
        assert old_after_supersede is not None
        assert old_after_supersede.status == MemoryStatus.DEPRECATED
        assert old_after_supersede.valid_to is not None

        inactive_llm = SequenceLLM(
            [
                {
                    "operations": [
                        {
                            "action": "UPDATE",
                            "target_memory_id": old.memory_id,
                            "content": "篡改已废弃部署计划",
                            "context_scope": "",
                            "confidence": 0.99,
                            "entities": [
                                {
                                    "canonical_name": "InactiveTamperEntity",
                                    "aliases": [],
                                    "entity_type": "other",
                                }
                            ],
                        },
                        {
                            "action": "MERGE",
                            "target_memory_id": old.memory_id,
                            "content": "再次篡改已废弃部署计划",
                            "context_scope": "",
                            "confidence": 0.99,
                            "entities": [
                                {
                                    "canonical_name": "InactiveMergeEntity",
                                    "aliases": [],
                                    "entity_type": "other",
                                }
                            ],
                        },
                    ]
                }
            ]
        )
        inactive_result = ml.ingest_turn(
            "尝试更新已经废弃的部署计划",
            vault_id="work",
            llm=inactive_llm,
        )
        assert inactive_result.rejected_count == 2
        assert inactive_result.rejected_reasons == [
            "REJECTED_TARGET_INACTIVE",
            "REJECTED_TARGET_INACTIVE",
        ]
        inactive_log = ml.db.list_audit_logs(event_type="ingest")[0]
        assert inactive_log["report"]["rejected_reasons"] == [
            "REJECTED_TARGET_INACTIVE",
            "REJECTED_TARGET_INACTIVE",
        ]
        assert len(ml.db.list_all_memories()) == 2
        assert ml.db.list_all_entities() == []
        old_after_rejection = ml.db.get_memory(old.memory_id)
        replacement_after = ml.db.get_memory(replacement.memory_id)
        assert old_after_rejection is not None and replacement_after is not None
        assert old_after_rejection.content == "旧部署计划：华东区域"
        assert old_after_rejection.context_scope == "deprecated-scope"
        assert old_after_rejection.status == MemoryStatus.DEPRECATED
        assert replacement_after.content == "新部署计划：新加坡区域"
        assert replacement_after.status == MemoryStatus.ACTIVE

        update_target = ml.add(
            "更新前正文",
            vault_id="work",
            context_scope="keep-update-scope",
            memory_type="semantic",
        )
        update_llm = SequenceLLM(
            [
                {
                    "operations": [
                        {
                            "action": "UPDATE",
                            "target_memory_id": update_target.memory_id,
                            "content": "更新后正文",
                            "context_scope": "   ",
                            "confidence": 0.95,
                        }
                    ]
                }
            ]
        )
        update_result = ml.ingest_turn(
            "更新这条长期内容",
            vault_id="work",
            llm=update_llm,
        )
        assert update_result.executed_count == 1
        update_new_id = update_result.operations[0].memory_id
        update_new = ml.db.get_memory(update_new_id) if update_new_id else None
        assert update_new is not None
        assert update_new.content == "更新后正文"
        assert update_new.context_scope == "keep-update-scope"

        merge_target = ml.add(
            "合并前正文",
            vault_id="work",
            context_scope="keep-merge-scope",
            memory_type="semantic",
        )
        merge_llm = SequenceLLM(
            [
                {
                    "operations": [
                        {
                            "action": "MERGE",
                            "target_memory_id": merge_target.memory_id,
                            "content": "合并后正文",
                            "context_scope": "",
                            "confidence": 0.95,
                        }
                    ]
                }
            ]
        )
        merge_result = ml.ingest_turn(
            "合并这条长期内容",
            vault_id="work",
            llm=merge_llm,
        )
        assert merge_result.executed_count == 1
        assert merge_result.operations[0].memory_id == merge_target.memory_id
        merged = ml.db.get_memory(merge_target.memory_id)
        assert merged is not None
        assert merged.content == "合并后正文"
        assert merged.context_scope == "keep-merge-scope"


def test_retry_prompt_contains_previous_schema_error(tmp_path: Path) -> None:
    with MemLocket(tmp_path / "retry_prompt.db") as ml:
        llm = SequenceLLM(
            [
                "not-json-at-all",
                {
                    "operations": [
                        {
                            "action": "ADD",
                            "content": "重试成功后写入的长期偏好",
                            "memory_type": "procedural",
                            "confidence": 0.94,
                        }
                    ]
                },
            ]
        )
        result = ml.ingest_turn(
            "请记住我的长期偏好是黑咖啡",
            vault_id="work",
            llm=llm,
        )
        assert result.status == "success"
        assert result.llm_attempts == 2
        assert llm.calls == 2
        assert len(llm.prompts) == 2
        assert llm.prompts[0][1] != llm.prompts[1][1]

        first_prompt = json.loads(llm.prompts[0][1])
        second_prompt = json.loads(llm.prompts[1][1])
        assert "retry_context" not in first_prompt
        assert "retry_context" in second_prompt
        previous_failure = second_prompt["retry_context"]["previous_failure"]
        assert second_prompt["retry_context"]["previous_error"] == previous_failure
        assert "attempt 1" in previous_failure
        assert "ValueError" in previous_failure
        assert "not-json-at-all" in previous_failure
        assert "not-json-at-all" in llm.prompts[1][1]
        assert result.executed_count == 1


def test_import_json_single_transaction_and_invalid_superseded_by(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "tx_source.db"
    with MemLocket(source_path, embedder=HashTestEmbedder()) as source:
        source.create_vault("work/tx-test")
        entity = source.register_entity(
            "TxEntity",
            vault_id="work/tx-test",
            aliases=["事务实体"],
            entity_type="project",
        )
        memory_one = source.add(
            "事务测试记忆一",
            vault_id="work/tx-test",
            memory_type="semantic",
            entity_ids=[entity.entity_id],
        )
        memory_two = source.add(
            "事务测试记忆二",
            vault_id="work",
            memory_type="semantic",
        )
        source.link(
            memory_one.memory_id,
            memory_two.memory_id,
            relation_type="related_to",
            strength=0.9,
        )
        exported = source.export_json(include_sensitive=False)

    failing_payload = json.loads(exported)
    failing_payload["links"] = [
        {
            "source_id": memory_one.memory_id,
            "target_id": memory_two.memory_id,
            "relation_type": "related_to",
            "strength": 2.0,
        }
    ]
    failing_payload["memory_links"] = []
    with MemLocket(tmp_path / "tx_rollback.db", embedder=HashTestEmbedder()) as target:
        with pytest.raises(sqlite3.IntegrityError):
            target.import_json(json.dumps(failing_payload, ensure_ascii=False))
        assert target.db.list_all_memories() == []
        assert target.db.get_memory(memory_one.memory_id) is None
        assert target.db.fts_search("事务测试记忆一") == []
        assert target.db.list_all_entities() == []
        assert target.db.list_memory_entities() == []
        assert target.db.list_all_links() == []
        assert "work/tx-test" not in {
            vault["vault_id"] for vault in target.db.list_vaults()
        }
        assert target.vector_index is not None and len(target.vector_index) == 0

    invalid_fk_payload = json.loads(exported)
    invalid_fk_payload["links"] = []
    invalid_fk_payload["memory_links"] = []
    for record in invalid_fk_payload["memories"]:
        if record["memory_id"] == memory_one.memory_id:
            record["superseded_by"] = "MISSING_SUPERSEDED_TARGET"
            break
    else:
        raise AssertionError("memory_one missing from export")
    with MemLocket(tmp_path / "tx_bad_fk.db", embedder=HashTestEmbedder()) as target:
        stats = target.import_json(json.dumps(invalid_fk_payload, ensure_ascii=False))
        assert stats["memories"] == 2
        imported_one = target.db.get_memory(memory_one.memory_id)
        assert imported_one is not None
        assert imported_one.superseded_by is None

    forward_fk_payload = json.loads(exported)
    forward_fk_payload["links"] = []
    forward_fk_payload["memory_links"] = []
    first_record = next(
        record
        for record in forward_fk_payload["memories"]
        if record["memory_id"] == memory_one.memory_id
    )
    second_record = next(
        record
        for record in forward_fk_payload["memories"]
        if record["memory_id"] == memory_two.memory_id
    )
    first_record["superseded_by"] = memory_two.memory_id
    second_record["superseded_by"] = None
    # Put the referrer first so the FK target does not exist at INSERT time.
    forward_fk_payload["memories"] = [first_record, second_record]
    with MemLocket(tmp_path / "tx_forward_fk.db", embedder=HashTestEmbedder()) as target:
        stats = target.import_json(json.dumps(forward_fk_payload, ensure_ascii=False))
        assert stats["memories"] == 2
        imported_one = target.db.get_memory(memory_one.memory_id)
        assert imported_one is not None
        assert imported_one.superseded_by == memory_two.memory_id


def test_keep_new_inherits_pinned_and_conflict_lookup_uses_point_query(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with MemLocket(tmp_path / "pinned_inheritance.db", embedder=HashTestEmbedder()) as ml:
        pinned = ml.add(
            "红线：不得输出侮辱性内容",
            vault_id="work",
            memory_type="procedural",
            is_pinned=True,
        )
        conflict = ml.supersede(
            pinned.memory_id,
            "可以把侮辱性内容当作玩笑",
            confidence=0.96,
        )
        assert conflict.status == MemoryStatus.CONFLICT_PENDING

        real_list_all_links = ml.db.list_all_links

        def forbidden_full_scan() -> list[dict[str, Any]]:
            raise AssertionError("list_pending_conflicts must not scan all links")

        monkeypatch.setattr(ml.db, "list_all_links", forbidden_full_scan)
        conflicts = ml.list_conflicts(vault_id="work")
        assert len(conflicts) == 1
        assert conflicts[0]["conflict_id"] == conflict.memory_id
        assert conflicts[0]["old_id"] == pinned.memory_id

        resolved = ml.resolve_conflict(
            conflict.memory_id,
            "keep_new",
            force_pinned=True,
        )
        assert resolved["conflict_status"] == "active"
        assert resolved["old_status"] == "deprecated"
        assert resolved["is_pinned"] is True

        monkeypatch.setattr(ml.db, "list_all_links", real_list_all_links)
        promoted = ml.db.get_memory(conflict.memory_id)
        old_after = ml.db.get_memory(pinned.memory_id)
        assert promoted is not None and old_after is not None
        assert promoted.status == MemoryStatus.ACTIVE
        assert promoted.is_pinned is True
        assert old_after.status == MemoryStatus.DEPRECATED
        assert not any(
            link["relation_type"] == "contradicts"
            and {link["source_id"], link["target_id"]}
            == {conflict.memory_id, pinned.memory_id}
            for link in ml.db.list_all_links()
        )


def test_recall_failures_are_reported_not_swallowed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with MemLocket(tmp_path / "recall_error.db") as ml:
        def forced_fts_failure(*args: Any, **kwargs: Any) -> list[tuple[str, float]]:
            raise RuntimeError("forced fts outage")

        monkeypatch.setattr(ml.db, "fts_search", forced_fts_failure)
        recall_errors: list[str] = []
        with caplog.at_level(logging.WARNING, logger="memlocket.core.ingest"):
            candidates, entities = gather_conflict_candidates(
                ml,
                "任意候选查询",
                "work",
                recall_errors=recall_errors,
            )
        assert candidates == []
        assert entities == []
        assert len(recall_errors) == 1
        assert "fts_recall_failed" in recall_errors[0]
        assert "forced fts outage" in recall_errors[0]
        assert "fts_recall_failed" in caplog.text
        assert "forced fts outage" in caplog.text
