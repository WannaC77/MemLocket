"""Zero-model reflection analysis and strictly validated episodic rule distillation."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from memlocket.core.llm import extract_json_loose
from memlocket.core.models import MemoryItem, PrivacyLevel, utc_now_iso

if TYPE_CHECKING:
    from memlocket.sdk import MemLocket

_PRIVACY_RANK = {
    PrivacyLevel.PUBLIC: 0,
    PrivacyLevel.NORMAL: 1,
    PrivacyLevel.SENSITIVE: 2,
}


def _highest_privacy(items: list[MemoryItem]) -> PrivacyLevel:
    """Return the monotonic highest privacy level represented by source rows."""
    if not items:
        return PrivacyLevel.NORMAL
    return max((item.privacy_level for item in items), key=_PRIVACY_RANK.__getitem__)


def _audit_safe_report(report: dict[str, Any]) -> dict[str, Any]:
    """Strip all body text from reflect audit payloads when sensitivity is included."""
    return {
        "vault_id": report.get("vault_id"),
        "days": report.get("days"),
        "include_sensitive": True,
        "audit_scope": "ids_and_stats_only",
        "pin_suggestion_ids": [
            entry.get("memory_id") for entry in report.get("pin_suggestions", [])
        ],
        "low_utility_candidate_ids": [
            entry.get("memory_id") for entry in report.get("low_utility_candidates", [])
        ],
        "cooccurrence_cluster_ids": [
            cluster.get("cluster_id") for cluster in report.get("cooccurrence_clusters", [])
        ],
        "cooccurrence_cluster_memory_ids": {
            str(cluster.get("cluster_id")): list(cluster.get("memory_ids", []))
            for cluster in report.get("cooccurrence_clusters", [])
        },
        "draft_rule_count": len(report.get("draft_rules", [])),
        "draft_rule_source_memory_ids": [
            list(rule.get("source_memory_ids", []))
            for rule in report.get("draft_rules", [])
        ],
        "rejected_draft_rules": report.get("rejected_draft_rules", 0),
        "applied_rule_ids": list(report.get("applied_rule_ids", [])),
        "applied_links": report.get("applied_links", 0),
        "llm_used": report.get("llm_used", False),
    }



class DistilledRule(BaseModel):
    """One model-proposed rule; Pydantic is the structural trust boundary."""

    model_config = ConfigDict(extra="forbid")

    content: str = Field(min_length=1, max_length=4000)
    memory_type: Literal["semantic", "procedural"] = "procedural"
    source_memory_ids: list[str] = Field(min_length=1, max_length=12)
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    reason: str = Field(default="", max_length=2000)

    @model_validator(mode="after")
    def _unique_sources(self) -> "DistilledRule":
        self.source_memory_ids = list(dict.fromkeys(self.source_memory_ids))
        if not self.content.strip():
            raise ValueError("rule content must not be blank")
        return self


class DistilledRulePlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rules: list[DistilledRule] = Field(default_factory=list, max_length=20)


_DISTILL_SYSTEM_PROMPT = """You are MemLocket's conservative reflection engine.
Return strict JSON only, with this exact shape:
{"rules":[{"content":"...","memory_type":"semantic|procedural","source_memory_ids":["..."],"confidence":0.0,"reason":"..."}]}
Rules must be supported only by the supplied episodic clusters. Source IDs must
come from the same cluster as the rule. Do not invent IDs or unsupplied facts.
Return an empty rules array when no stable rule is justified. No markdown."""


class ReflectionService:
    """Produce offline, privacy-scoped suggestions; LLM distillation is opt-in."""

    def __init__(self, sdk: "MemLocket") -> None:
        self.sdk = sdk
        self.db = sdk.db

    @staticmethod
    def _item_summary(item: MemoryItem) -> dict[str, Any]:
        return {
            "memory_id": item.memory_id,
            "vault_id": item.vault_id,
            "memory_type": item.memory_type.value,
            "content": item.content,
            "confidence": item.confidence,
            "mention_count": item.mention_count,
            "recall_count": item.recall_count,
            "created_at": item.created_at,
            "updated_at": item.updated_at,
        }

    def _clusters(
        self,
        *,
        vault_id: str | None,
        days: int,
        include_sensitive: bool,
        now: datetime,
    ) -> list[dict[str, Any]]:
        candidates = self.db.list_reflection_episodic_candidates(
            days=days,
            vault_id=vault_id,
            include_sensitive=include_sensitive,
            now_iso=now.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        )
        by_id = {item.memory_id: item for item in candidates}
        if len(by_id) < 2:
            return []

        parent = {memory_id: memory_id for memory_id in by_id}

        def find(value: str) -> str:
            while parent[value] != value:
                parent[value] = parent[parent[value]]
                value = parent[value]
            return value

        def union(left: str, right: str) -> None:
            root_left, root_right = find(left), find(right)
            if root_left != root_right:
                parent[root_right] = root_left

        edge_evidence: dict[tuple[str, str], set[str]] = {}
        strong_edges = self.db.list_strong_cooccurrence_edges(
            list(by_id), min_strength=0.65
        )
        for left, right, strength in strong_edges:
            if left not in by_id or right not in by_id:
                continue
            left_item, right_item = by_id[left], by_id[right]
            if left_item.vault_id != right_item.vault_id:
                continue
            if left_item.privacy_level != right_item.privacy_level:
                continue
            key = tuple(sorted((left, right)))
            edge_evidence.setdefault(key, set()).add(f"co_occurs:{strength:.2f}")
            union(left, right)

        shared_entity_edges = self.db.list_shared_entity_pairs(list(by_id))
        for left, right, entity_id in shared_entity_edges:
            if left not in by_id or right not in by_id:
                continue
            left_item, right_item = by_id[left], by_id[right]
            if left_item.vault_id != right_item.vault_id:
                continue
            if left_item.privacy_level != right_item.privacy_level:
                continue
            key = tuple(sorted((left, right)))
            edge_evidence.setdefault(key, set()).add(f"entity:{entity_id}")
            union(left, right)

        groups: dict[str, list[str]] = {}
        for memory_id in sorted(by_id):
            groups.setdefault(find(memory_id), []).append(memory_id)

        clusters: list[dict[str, Any]] = []
        for members in sorted(groups.values(), key=lambda values: values[0]):
            if len(members) < 2:
                continue
            member_set = set(members)
            evidence = sorted(
                {
                    marker
                    for (left, right), markers in edge_evidence.items()
                    if left in member_set and right in member_set
                    for marker in markers
                }
            )
            first = by_id[members[0]]
            clusters.append(
                {
                    "cluster_id": f"cluster-{len(clusters) + 1}",
                    "vault_id": first.vault_id,
                    "memory_ids": members,
                    "memories": [self._item_summary(by_id[item_id]) for item_id in members],
                    "evidence": evidence,
                }
            )
        return clusters

    def _distill(
        self,
        clusters: list[dict[str, Any]],
        llm: Any,
    ) -> tuple[list[DistilledRule], dict[str, Any], int]:
        prompt_payload = {
            "task": "distill_stable_rules_from_episodic_clusters",
            "clusters": clusters,
            "output_schema": {
                "rules": [
                    {
                        "content": "string",
                        "memory_type": "semantic|procedural",
                        "source_memory_ids": ["existing IDs from one cluster"],
                        "confidence": "0..1",
                        "reason": "string",
                    }
                ]
            },
        }
        raw, meta = llm.chat_json(
            _DISTILL_SYSTEM_PROMPT,
            json.dumps(prompt_payload, ensure_ascii=False),
            max_tokens=2048,
        )
        data = extract_json_loose(raw) if isinstance(raw, str) else raw
        plan = DistilledRulePlan.model_validate(data)
        cluster_sources = {
            cluster["cluster_id"]: set(cluster["memory_ids"]) for cluster in clusters
        }
        valid: list[DistilledRule] = []
        rejected = 0
        for rule in plan.rules:
            source_set = set(rule.source_memory_ids)
            matching = [
                cluster_id
                for cluster_id, sources in cluster_sources.items()
                if source_set.issubset(sources)
            ]
            if len(matching) != 1:
                rejected += 1
                continue
            valid.append(
                rule.model_copy(
                    update={"source_memory_ids": sorted(source_set)}
                )
            )
        return valid, (meta if isinstance(meta, dict) else {}), rejected

    def reflect(
        self,
        *,
        vault_id: str | None = None,
        days: int = 14,
        llm: Any | None = None,
        apply: bool = False,
        include_sensitive: bool = False,
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc)
        pin_suggestions = self.sdk.suggest_pins(
            vault_id=vault_id,
            min_mentions=3,
            min_ema=1.5,
            min_confidence=0.80,
            limit=5,
            include_sensitive=include_sensitive,
            now_utc=now,
        )
        low_utility = self.db.list_low_utility_candidates(
            vault_id=vault_id,
            min_recall=5,
            include_sensitive=include_sensitive,
            limit=50,
            now_iso=now.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        )
        clusters = self._clusters(
            vault_id=vault_id,
            days=max(0, int(days)),
            include_sensitive=include_sensitive,
            now=now,
        )

        draft_rules: list[DistilledRule] = []
        llm_meta: dict[str, Any] = {}
        rejected_draft_rules = 0
        if llm is not None and clusters:
            draft_rules, llm_meta, rejected_draft_rules = self._distill(clusters, llm)

        applied_rule_ids: list[str] = []
        applied_links = 0
        if apply and draft_rules:
            source_lookup = {
                memory_id: item
                for cluster in clusters
                for memory_id in cluster["memory_ids"]
                for item in [self.db.get_memory(memory_id)]
                if item is not None
            }
            for rule in draft_rules:
                source_items = [
                    source_lookup[source_id]
                    for source_id in rule.source_memory_ids
                    if source_id in source_lookup
                ]
                if not source_items:
                    continue
                vaults = {item.vault_id for item in source_items}
                if len(vaults) != 1:
                    continue
                target_vault = next(iter(vaults))
                rule_privacy = _highest_privacy(source_items)
                new_item = self.sdk.add(
                    content=rule.content.strip(),
                    vault_id=target_vault,
                    memory_type=rule.memory_type,
                    privacy_level=rule_privacy,
                    confidence=rule.confidence,
                    raw_excerpt=json.dumps(
                        {
                            "source_memory_ids": rule.source_memory_ids,
                            "reason": rule.reason,
                        },
                        ensure_ascii=False,
                    ),
                    write_reason="reflect:distilled",
                )
                applied_rule_ids.append(new_item.memory_id)
                for source_id in rule.source_memory_ids:
                    self.sdk.link(
                        new_item.memory_id,
                        source_id,
                        relation_type="derived_from",
                        strength=0.85,
                    )
                    applied_links += 1

        report: dict[str, Any] = {
            "vault_id": vault_id,
            "days": max(0, int(days)),
            "include_sensitive": bool(include_sensitive),
            "pin_suggestions": pin_suggestions,
            "low_utility_candidates": [
                self._item_summary(item) for item in low_utility
            ],
            "cooccurrence_clusters": clusters,
            "draft_rules": [rule.model_dump(mode="json") for rule in draft_rules],
            "rejected_draft_rules": rejected_draft_rules,
            "applied_rule_ids": applied_rule_ids,
            "applied_links": applied_links,
            "llm_used": bool(llm is not None and clusters),
            "llm_meta": llm_meta,
        }
        if apply and applied_rule_ids:
            report["audit_log_id"] = self.db.write_audit_log(
                event_type="reflect",
                vault_id=vault_id or "mixed",
                report_dict=(_audit_safe_report(report) if include_sensitive else report),
            )
        return report


__all__ = ["DistilledRule", "DistilledRulePlan", "ReflectionService"]

