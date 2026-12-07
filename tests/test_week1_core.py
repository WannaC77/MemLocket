"""Adversarial Week 1 verification suite: positive + negative gates, privacy, TTL, FTS5 CJK, and P95 latency."""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from memlocket import MemLocket, MemoryStatus, MemoryType, PrivacyLevel
from memlocket.core.llm import extract_json_loose
from memlocket.core.vector import HashTestEmbedder


def _iso_offset(days: float = 0.0, hours: float = 0.0) -> str:
    dt = datetime.now(timezone.utc) + timedelta(days=days, hours=hours)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def test_bilingual_fts5_2char_chinese_and_injection_safety(tmp_path: Path) -> None:
    """Zero-C-extension FTS5 must recall 2-char Chinese words, code identifiers, and survive FTS syntax injection."""
    db_file = tmp_path / "cjk.db"
    with MemLocket(db_file) as ml:
        m1 = ml.add("Python 升级后遇到 _multiarray_umath 报错需要清理 PYTHONPATH", vault_id="work", memory_type="episodic")
        m2 = ml.add("海鲜过敏，外出聚餐严禁点虾蟹类", vault_id="life", memory_type="procedural", is_pinned=False)
        ml.add("使用 bge-m3 本地模型做中英文检索对比", vault_id="work", memory_type="semantic")

        # 2-char Chinese word '报错' + code subtoken 'multiarray'
        p1 = ml.pack("报错 multiarray", vault_id="work")
        assert p1.report.mode == "fts_only_degraded"
        assert any(m.memory_id == m1.memory_id for m in p1.l1_items)

        # 2-char Chinese word '过敏'
        p2 = ml.pack("过敏", vault_id="life")
        assert any(m.memory_id == m2.memory_id for m in p2.l1_items)

        # Malicious FTS5 syntax injection must not raise OperationalError
        p3 = ml.pack('报错 NOT "OR" : * - () ^ bge-m3', vault_id="work")
        assert p3.report.latency_ms >= 0.0
        assert len(p3.l1_items) >= 1


def test_hierarchical_vault_isolation_and_dir_binding(tmp_path: Path) -> None:
    """Sibling projects must be isolated; parent vault contributes procedural/pinned only; .memlocket-vault binds at 0ms."""
    repo_a = tmp_path / "repo_a" / "sub" / "nested"
    repo_a.mkdir(parents=True)
    (tmp_path / "repo_a" / ".memlocket-vault").write_text("# auto vault\nwork/project-a\n", encoding="utf-8")

    with MemLocket(tmp_path / "vaults.db") as ml:
        ml.create_vault("work/project-a")
        ml.create_vault("work/project-b")

        parent_rule = ml.add("所有项目测试前必须设置 PYTHONUTF8=1 编码规范", vault_id="work", memory_type="procedural")
        parent_epi = ml.add("上周普通工作会议记录编码讨论", vault_id="work", memory_type="episodic")
        proj_a = ml.add("project-a 使用 SQLite WAL 编码存储记忆", vault_id="work/project-a", memory_type="semantic")
        proj_b = ml.add("project-b 专用编码秘钥与部署脚本", vault_id="work/project-b", memory_type="semantic")

        pack = ml.pack("编码规范存储", cwd=repo_a)
        assert pack.report.vault == "work/project-a"
        assert pack.report.route_source == "dir_binding"

        selected_ids = {m.memory_id for m in pack.l1_items}
        assert proj_a.memory_id in selected_ids
        assert parent_rule.memory_id in selected_ids
        assert proj_b.memory_id not in selected_ids
        assert parent_epi.memory_id not in selected_ids

        excluded_map = {e.memory_id: e.reason for e in pack.report.excluded}
        assert excluded_map.get(proj_b.memory_id) == "BLOCKED_BY_VAULT"
        assert excluded_map.get(parent_epi.memory_id) == "BLOCKED_BY_VAULT"


def test_privacy_iron_gate_blocks_sensitive_in_work_mixed_and_1hop(tmp_path: Path) -> None:
    """Negative gate: sensitive life memory must NEVER leak into work, Mixed (70/30), or 1-hop links."""
    with MemLocket(tmp_path / "privacy.db", embedder=HashTestEmbedder()) as ml:
        secret = ml.add(
            "私密健康诊断：对青霉素严重过敏，切勿公开",
            vault_id="life",
            memory_type="semantic",
            privacy_level=PrivacyLevel.SENSITIVE,
        )
        normal_life = ml.add(
            "日常饮食习惯：爱吃咖啡和拉面",
            vault_id="life",
            memory_type="procedural",
            privacy_level=PrivacyLevel.NORMAL,
        )
        work_note = ml.add(
            "医疗健康文档写作模板需要核查过敏反应章节",
            vault_id="work",
            memory_type="semantic",
        )
        # Deliberately create a strong 1-hop link from work_note to secret to test 1-hop privacy enforcement
        ml.link(work_note.memory_id, secret.memory_id, relation_type="related_to", strength=0.95)

        # 1. Pure work query -> secret MUST be blocked (both direct & 1-hop)
        p_work = ml.pack("过敏健康诊断", vault_id="work")
        assert secret.memory_id not in {m.memory_id for m in p_work.l1_items + p_work.l0_items}
        assert any(
            e.memory_id == secret.memory_id and e.reason == "BLOCKED_BY_PRIVACY_GATE"
            for e in p_work.report.excluded
        )

        # 2. Mixed mode (work 70% + life 30%) -> normal_life allowed, secret MUST STILL BE BLOCKED
        p_mixed = ml.pack("咖啡过敏健康诊断", vault_id="work", mixed_secondary="life")
        assert p_mixed.report.is_mixed is True
        mixed_ids = {m.memory_id for m in p_mixed.l1_items}
        assert normal_life.memory_id in mixed_ids
        assert secret.memory_id not in mixed_ids
        assert any(
            e.memory_id == secret.memory_id and e.reason == "BLOCKED_BY_PRIVACY_GATE"
            for e in p_mixed.report.excluded
        )

        # 3. Pure life non-mixed query -> secret IS allowed
        p_life = ml.pack("青霉素过敏诊断", vault_id="life")
        assert secret.memory_id in {m.memory_id for m in p_life.l1_items}


def test_bitemporal_supersede_and_ttl_overwrite_guards(tmp_path: Path) -> None:
    """Short-term TTL cannot overwrite long-term preference; pinned cannot auto-overwrite; expired TTL blocked."""
    with MemLocket(tmp_path / "bitemporal.db", embedder=HashTestEmbedder()) as ml:
        # 1. Long-term preference protected against short-term TTL
        long_pref = ml.add("长期饮食偏好：爱吃重口味辣菜", vault_id="life", memory_type="procedural")
        short_today = ml.supersede(long_pref.memory_id, "今天嗓子不舒服想吃清淡点", ttl_hours=24)
        assert short_today.ttl_expires_at is not None
        refreshed_old = ml.db.get_memory(long_pref.memory_id)
        assert refreshed_old is not None and refreshed_old.status == MemoryStatus.ACTIVE

        # 2. Pinned redline cannot be auto-overwritten without force_pinned=True
        pinned_rule = ml.add("输出严禁使用敷衍措辞", vault_id="shared", memory_type="procedural", is_pinned=True)
        conflict_cand = ml.supersede(pinned_rule.memory_id, "输出可以适当客套", confidence=0.95)
        assert conflict_cand.status == MemoryStatus.CONFLICT_PENDING
        assert ml.db.get_memory(pinned_rule.memory_id).status == MemoryStatus.ACTIVE  # type: ignore[union-attr]

        # 3. Legitimate bi-temporal supersede (old item marked deprecated + valid_to + superseded_by)
        old_plan = ml.add("基础设施计划：继续使用 SQLite", vault_id="work", memory_type="semantic")
        new_plan = ml.supersede(old_plan.memory_id, "基础设施计划：迁移至 PostgreSQL 与 Rust 服务", confidence=0.92)
        p_plan = ml.pack("基础设施计划 SQLite PostgreSQL Rust", vault_id="work")
        l1_ids = {m.memory_id for m in p_plan.l1_items}
        assert new_plan.memory_id in l1_ids
        assert old_plan.memory_id not in l1_ids
        assert any(
            e.memory_id == old_plan.memory_id and e.reason == "SUPERSEDED"
            for e in p_plan.report.excluded
        )

        # 4. Expired TTL blocked deterministically
        expired = ml.add(
            "临时提醒：今天下午三点去拿快递",
            vault_id="life",
            memory_type="episodic",
            ttl_expires_at=_iso_offset(hours=-2),
        )
        p_exp = ml.pack("拿快递临时提醒", vault_id="life")
        assert expired.memory_id not in {m.memory_id for m in p_exp.l1_items}
        assert any(
            e.memory_id == expired.memory_id and e.reason == "EXPIRED_TTL"
            for e in p_exp.report.excluded
        )


def test_cascade_hard_delete_and_zero_ghost_residue(tmp_path: Path) -> None:
    """Hard delete leaves zero residue in SQLite, FTS5, entities, links, and vector sidecar."""
    embedder = HashTestEmbedder()
    with MemLocket(tmp_path / "delete.db", embedder=embedder) as ml:
        ent = ml.register_entity("Euler", vault_id="work", aliases=["数模引擎"])
        m1 = ml.add("Euler 引擎的临时调试密码 token_xyz_999", vault_id="work", entity_ids=[ent.entity_id])
        m2 = ml.add("Euler 项目主仓库路径", vault_id="work", entity_ids=[ent.entity_id])
        ml.link(m1.memory_id, m2.memory_id, relation_type="related_to", strength=0.9)

        assert ml.forget(m1.memory_id) is True
        assert ml.db.get_memory(m1.memory_id) is None
        assert ml.db.fts_search("token_xyz_999") == []
        assert ml.db.get_1hop_neighbors([m2.memory_id]) == []
        assert ml.vector_index is not None and len(ml.vector_index) == 1

        # Simulate stale ghost vector ID left in sidecar -> SQLite gate must still block it 100%
        ghost_vec = embedder.embed(["token_xyz_999"])[0]
        ml.vector_index.upsert("GHOST_DELETED_ID", ghost_vec)
        pack = ml.pack("token_xyz_999", vault_id="work")
        assert "GHOST_DELETED_ID" not in {m.memory_id for m in pack.l1_items}
        assert any(
            e.memory_id == "GHOST_DELETED_ID" and e.reason == "DELETED_OR_MISSING"
            for e in pack.report.excluded
        )


def test_cross_process_wal_hot_buffer_and_entity_alias_and_decay(tmp_path: Path) -> None:
    """WAL hot buffer is immediately visible to another client; aliases match; procedural 90d review flagged."""
    db_file = tmp_path / "shared_wal.db"
    client_a = MemLocket(db_file)
    client_b = MemLocket(db_file)
    try:
        # Client A stages a hot buffer item; Client B sees it immediately in L0
        staged = client_a.stage("刚刚在 Cursor 里决定把向量文件改成 float16", vault_id="work")
        pack_b = client_b.pack("随便聊聊", vault_id="work")
        assert any(m.memory_id == staged.memory_id for m in pack_b.l0_items)

        # Entity alias matching ('Espresso' matches canonical '意式浓缩')
        ent = client_a.register_entity("意式浓缩", vault_id="life", aliases=["Espresso", "黑咖"])
        m_espresso = client_a.add("非常喜欢喝意式浓缩的黑咖", vault_id="life", entity_ids=[ent.entity_id])
        p_alias = client_b.pack("今晚想喝 Espresso", vault_id="life")
        assert any(m.memory_id == m_espresso.memory_id for m in p_alias.l1_items)

        # Procedural rule > 90 days old: decay stays 1.0 AND flagged in needs_review_ids
        old_proc = client_a.add(
            "代码评审必须逐行对抗式核验",
            vault_id="work",
            memory_type="procedural",
            created_at=_iso_offset(days=-120),
            last_validated_at=_iso_offset(days=-120),
        )
        p_rev = client_b.pack("代码评审对抗式核验", vault_id="work")
        trace = next(t for t in p_rev.report.selected if t.memory_id == old_proc.memory_id)
        assert trace.decay == 1.0
        assert old_proc.memory_id in p_rev.report.needs_review_ids

        # Session debounce: 1 stray life turn in work session stays in work; 2nd consecutive flips to life
        r1 = client_a.router.route("修复 python sqlite 报错", session_id="s1")
        r2 = client_a.router.route("中午吃什么外卖", session_id="s1")
        r3 = client_a.router.route("推荐一家咖啡外卖", session_id="s1")
        assert r1.primary_vault == "work"
        assert r2.primary_vault == "work" and r2.source == "session_sticky"
        assert r3.primary_vault == "life"

        # Privacy-safe Markdown & JSON exports exclude sensitive items by default
        client_a.add("极度私密银行卡备注", vault_id="life", privacy_level=PrivacyLevel.SENSITIVE)
        md_safe = client_a.export_markdown(include_sensitive=False)
        json_safe = json.loads(client_a.export_json(include_sensitive=False))
        assert "极度私密银行卡备注" not in md_safe
        assert all(m["privacy_level"] != "sensitive" for m in json_safe["memories"])
    finally:
        client_a.close()
        client_b.close()


def test_loose_json_extractor_for_deepseek_outputs() -> None:
    fenced = "好的，分析结果如下：\n```json\n{\"action\": \"ADD\", \"confidence\": 0.92}\n```\n完成。"
    assert extract_json_loose(fenced) == {"action": "ADD", "confidence": 0.92}
    with pytest.raises(ValueError):
        extract_json_loose("no json here")


def test_latency_benchmark_500_memories_offline_and_hybrid(tmp_path: Path) -> None:
    """Performance gate: offline pure FTS5 P95 must stay well below 30 ms on 500 bilingual memories."""
    embedder = HashTestEmbedder(dim=256)
    with MemLocket(tmp_path / "bench.db", embedder=embedder) as ml:
        # Bulk insert 500 bilingual memories
        for i in range(500):
            ml.add(
                f"第 {i} 条工作笔记：SQLite FTS5 与 Python 性能调优实验记录 topic_{i % 25}",
                vault_id="work",
                memory_type="semantic" if i % 2 == 0 else "episodic",
            )

        # Measure Hybrid RRF (FTS5 + numpy float16)
        hybrid_latencies: list[float] = []
        for i in range(30):
            p = ml.pack(f"SQLite 性能调优 topic_{i % 25}", vault_id="work")
            assert p.report.mode == "hybrid_rrf"
            hybrid_latencies.append(p.report.latency_ms)

        # Measure Offline FTS5-only degraded mode
        ml.retriever.embedder = None
        offline_latencies: list[float] = []
        for i in range(30):
            p = ml.pack(f"SQLite 性能调优 topic_{i % 25}", vault_id="work")
            assert p.report.mode == "fts_only_degraded"
            offline_latencies.append(p.report.latency_ms)

        hybrid_latencies.sort()
        offline_latencies.sort()
        p95_hybrid = hybrid_latencies[int(0.95 * len(hybrid_latencies))]
        p95_offline = offline_latencies[int(0.95 * len(offline_latencies))]
        print(f"\n[Benchmark 500 memories] P95 offline FTS5: {p95_offline:.2f} ms | P95 hybrid numpy: {p95_hybrid:.2f} ms")
        assert p95_offline < 30.0
        assert p95_hybrid < 50.0


def test_vector_rebuild_and_model_switch(tmp_path: Path) -> None:
    """Switching embedding model drops stale vector sidecar cleanly and rebuilds in one O(N) pass."""
    db_file = tmp_path / "switch.db"
    with MemLocket(db_file, embedder=HashTestEmbedder(dim=128)) as ml1:
        m1 = ml1.add("切换嵌入模型后应可一键重建全部向量", vault_id="work")
        m2 = ml1.add("旧向量维度 128 不应与新维度 256 冲突", vault_id="work")
        assert ml1.vector_index is not None and len(ml1.vector_index) == 2

    # Re-open with a different model & dim -> stale sidecar auto-cleared, rebuild restores 2 items
    with MemLocket(db_file, embedder=HashTestEmbedder(dim=256)) as ml2:
        assert ml2.vector_index is not None and len(ml2.vector_index) == 0
        rebuilt = ml2.rebuild_vectors()
        assert rebuilt == 2
        assert len(ml2.vector_index) == 2
        p = ml2.pack("重建向量维度冲突", vault_id="work")
        assert p.report.mode == "hybrid_rrf"
        assert {m1.memory_id, m2.memory_id} & {m.memory_id for m in p.l1_items}
