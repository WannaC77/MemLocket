"""Week 2 governance: conflict arbitration, review queues, and portable JSON import."""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Literal

from memlocket.core.db import SCHEMA_VERSION
from memlocket.core.models import (
    EntityRecord,
    MemoryItem,
    MemoryStatus,
    MemoryType,
    PrivacyLevel,
    compute_effective_mention_ema,
    utc_now_iso,
)

if TYPE_CHECKING:
    from memlocket.sdk import MemLocket


def rank_pin_candidates(
    candidates: list[MemoryItem],
    *,
    now_utc: datetime,
    min_ema: float = 1.5,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Apply real-time EMA filtering and produce the one shared suggestion shape."""
    ranked: list[tuple[float, MemoryItem]] = []
    for item in candidates:
        effective = compute_effective_mention_ema(
            item.mention_ema,
            item.last_mentioned_at,
            now_utc,
        )
        if effective >= float(min_ema):
            ranked.append((effective, item))
    ranked.sort(
        key=lambda pair: (
            -pair[0],
            -pair[1].mention_count,
            -pair[1].confidence,
            pair[1].updated_at,
            pair[1].memory_id,
        )
    )
    payload: list[dict[str, Any]] = []
    for effective, item in ranked[: max(0, int(limit))]:
        payload.append(
            {
                "memory_id": item.memory_id,
                "vault_id": item.vault_id,
                "memory_type": item.memory_type.value,
                "content": item.content,
                "mention_count": item.mention_count,
                "recall_count": item.recall_count,
                "effective_ema": round(effective, 6),
                "confidence": item.confidence,
                "reason": "frequent_and_confident_real_mentions",
            }
        )
    return payload


class GovernanceService:
    """All read/repair operations that must stay auditable and explicit."""

    def __init__(self, sdk: "MemLocket") -> None:
        self.sdk = sdk
        self.db = sdk.db

    # ---- Conflict inspection & resolution ----

    @staticmethod
    def _summary(item: MemoryItem) -> dict[str, Any]:
        return {
            "memory_id": item.memory_id,
            "vault_id": item.vault_id,
            "content": item.content,
            "confidence": item.confidence,
            "raw_excerpt": item.raw_excerpt,
            "created_at": item.created_at,
            "updated_at": item.updated_at,
            "status": item.status.value,
            "memory_type": item.memory_type.value,
            "privacy_level": item.privacy_level.value,
            "is_pinned": item.is_pinned,
        }

    def _linked_old_id(self, conflict_id: str) -> str | None:
        # Point lookup by conflict id; never scan every memory link.
        return self.db.get_contradicts_counterpart(conflict_id)

    def list_pending_conflicts(self, vault_id: str | None = None) -> list[dict[str, Any]]:
        pending = self.db.list_conflicts_by_status(vault_id=vault_id)
        pending.sort(key=lambda item: item.created_at, reverse=True)
        result: list[dict[str, Any]] = []
        for conflict in pending:
            old_id = self._linked_old_id(conflict.memory_id)
            old = self.db.get_memory(old_id) if old_id else None
            new_summary = self._summary(conflict)
            old_summary = self._summary(old) if old is not None else None
            entry: dict[str, Any] = {
                "conflict_id": conflict.memory_id,
                "new_memory_id": conflict.memory_id,
                "old_id": old.memory_id if old is not None else None,
                "old_memory_id": old.memory_id if old is not None else None,
                # Nested keeps both sides lossless; the top-level new fields make
                # simple list UIs pleasant and are aliases, not separate data.
                "conflict": new_summary,
                "new": new_summary,
                "new_memory": new_summary,
                "old": old_summary,
                "old_memory": old_summary,
                "original": old_summary,
                "original_memory": old_summary,
                **new_summary,
            }
            if old_summary is not None:
                entry.update(
                    {
                        "old_content": old_summary["content"],
                        "old_vault_id": old_summary["vault_id"],
                        "old_confidence": old_summary["confidence"],
                        "old_raw_excerpt": old_summary["raw_excerpt"],
                        "old_created_at": old_summary["created_at"],
                    }
                )
            result.append(entry)
        return result

    def resolve_conflict(
        self,
        conflict_id: str,
        decision: Literal["keep_new", "keep_old", "keep_both"],
        force_pinned: bool = False,
    ) -> dict[str, Any]:
        if decision not in {"keep_new", "keep_old", "keep_both"}:
            raise ValueError(f"Unsupported conflict decision: {decision}")
        conflict = self.db.get_memory(conflict_id)
        if conflict is None:
            raise ValueError(f"Conflict memory not found: {conflict_id}")
        if conflict.status != MemoryStatus.CONFLICT_PENDING:
            raise ValueError(f"Memory is not conflict_pending: {conflict_id}")

        old_id = self._linked_old_id(conflict_id)
        old = self.db.get_memory(old_id) if old_id else None
        if decision == "keep_new" and old is not None and old.is_pinned and not force_pinned:
            raise PermissionError(
                "Pinned redline cannot be superseded without force_pinned=True"
            )

        started = time.perf_counter()
        resolved = self.db.resolve_conflict_atomic(
            conflict_id,
            decision,
            force_pinned=force_pinned,
        )
        self._sync_conflict_vectors(decision, conflict_id, old_id)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        audit_id = self.db.write_audit_log(
            event_type="conflict_resolve",
            vault_id=conflict.vault_id,
            report_dict={
                "decision": decision,
                "force_pinned": force_pinned,
                "conflict_id": conflict_id,
                "old_id": old_id,
                "result": resolved,
            },
            latency_ms=elapsed_ms,
        )
        return {**resolved, "audit_log_id": audit_id}

    def _sync_conflict_vectors(
        self,
        decision: str,
        conflict_id: str,
        old_id: str | None,
    ) -> None:
        embedder = self.sdk.embedder
        vector_index = self.sdk.vector_index
        if embedder is None or vector_index is None:
            return
        if decision == "keep_new":
            if old_id:
                vector_index.delete(old_id)
            conflict = self.db.get_memory(conflict_id)
            if conflict is not None:
                vector = embedder.embed(
                    [f"{conflict.content} {conflict.context_scope}".strip()]
                )[0]
                vector_index.upsert(conflict.memory_id, vector)
        elif decision == "keep_old":
            vector_index.delete(conflict_id)
        else:  # keep_both
            conflict = self.db.get_memory(conflict_id)
            if conflict is not None:
                vector = embedder.embed(
                    [f"{conflict.content} {conflict.context_scope}".strip()]
                )[0]
                vector_index.upsert(conflict.memory_id, vector)

    def suggest_pins(
        self,
        vault_id: str | None = None,
        min_mentions: int = 3,
        min_ema: float = 1.5,
        min_confidence: float = 0.80,
        limit: int = 5,
        include_sensitive: bool = False,
        now_utc: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """Suggest durable, frequently-confirmed memories for explicit pinning."""
        now = now_utc or datetime.now(timezone.utc)
        candidates = self.db.list_pin_candidates(
            [vault_id] if vault_id else None,
            min_mentions=max(0, int(min_mentions)),
            min_confidence=max(0.0, min(1.0, float(min_confidence))),
            include_sensitive=bool(include_sensitive),
            limit=200,
            now_iso=now.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        )
        return rank_pin_candidates(
            candidates,
            now_utc=now,
            min_ema=max(0.0, float(min_ema)),
            limit=max(0, min(int(limit), 100)),
        )

    # ---- Review & freshness ----

    def list_recent_changes(
        self,
        days: int = 7,
        vault_id: str | None = None,
        include_sensitive: bool = False,
    ) -> list[MemoryItem]:
        return self.db.list_recent_memories(
            days=days,
            vault_id=vault_id,
            include_sensitive=include_sensitive,
        )

    def list_needs_review(
        self,
        review_days: int = 90,
        vault_id: str | None = None,
    ) -> list[MemoryItem]:
        return self.db.list_stale_procedural(
            review_days=review_days,
            vault_id=vault_id,
        )

    def mark_validated(self, memory_id: str) -> bool:
        item = self.db.get_memory(memory_id)
        if item is None:
            return False
        changed = self.db.mark_memory_validated(memory_id)
        if changed:
            self.db.write_audit_log(
                event_type="memory_validated",
                vault_id=item.vault_id,
                report_dict={
                    "memory_id": memory_id,
                    "memory_type": item.memory_type.value,
                },
            )
        return changed

    def cleanup_expired_staging(self, older_than_minutes: int = 30) -> int:
        return self.db.cleanup_expired_staging(older_than_minutes=older_than_minutes)

    # ---- JSON round-trip import ----

    @staticmethod
    def _as_list(payload: dict[str, Any], key: str) -> list[Any]:
        value = payload.get(key, [])
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError(f"Import field '{key}' must be a JSON array")
        return value

    def import_json(
        self,
        json_str: str,
        merge_strategy: Literal["skip_existing", "overwrite"] = "skip_existing",
    ) -> dict[str, int]:
        if merge_strategy not in {"skip_existing", "overwrite"}:
            raise ValueError(f"Unsupported merge_strategy: {merge_strategy}")
        try:
            payload = json.loads(json_str)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON export: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError("MemLocket export must be a JSON object")

        vault_records = self._as_list(payload, "vaults")
        entity_records = self._as_list(payload, "entities")
        memory_records = self._as_list(payload, "memories")
        memory_entity_records = self._as_list(payload, "memory_entities")
        link_records = self._as_list(payload, "links")
        if not link_records:
            link_records = self._as_list(payload, "memory_links")

        # Validate every memory row before mutating the destination database.
        memories: list[MemoryItem] = []
        for record in memory_records:
            if not isinstance(record, dict):
                raise ValueError("Each memories[] entry must be an object")
            validated = MemoryItem.model_validate(record)
            memories.append(validated.model_copy(update={"schema_version": SCHEMA_VERSION}))
        entities: list[EntityRecord] = []
        for record in entity_records:
            if not isinstance(record, dict):
                raise ValueError("Each entities[] entry must be an object")
            entities.append(EntityRecord.model_validate(record))

        for association in memory_entity_records:
            if not isinstance(association, dict):
                raise ValueError("Each memory_entities[] entry must be an object")
        for link in link_records:
            if not isinstance(link, dict):
                raise ValueError("Each links[] entry must be an object")

        # Every mutating statement below shares this one outer transaction.
        # Nested MemoryDB primitives detect the active transaction and therefore
        # defer COMMIT/ROLLBACK to this import boundary.
        with self.db.transaction():
            stats = self._import_validated_records(
                vault_records=vault_records,
                entities=entities,
                memories=memories,
                memory_entity_records=memory_entity_records,
                link_records=link_records,
                merge_strategy=merge_strategy,
            )

        if self.sdk.embedder is not None and self.sdk.vector_index is not None:
            self.sdk.rebuild_vectors()
        return stats

    def _import_validated_records(
        self,
        *,
        vault_records: list[Any],
        entities: list[EntityRecord],
        memories: list[MemoryItem],
        memory_entity_records: list[Any],
        link_records: list[Any],
        merge_strategy: Literal["skip_existing", "overwrite"],
    ) -> dict[str, int]:
        stats = {"vaults": 0, "entities": 0, "memories": 0, "links": 0, "skipped": 0}
        existing_vaults = {row["vault_id"] for row in self.db.list_vaults()}
        for record in vault_records:
            if not isinstance(record, dict) or not str(record.get("vault_id", "")).strip():
                raise ValueError("Each vaults[] entry needs vault_id")
            vault_id = str(record["vault_id"]).strip("/")
            self.db.ensure_vault(
                vault_id,
                parent_vault=record.get("parent_vault"),
                description=str(record.get("description") or ""),
            )
            if vault_id not in existing_vaults:
                stats["vaults"] += 1
                existing_vaults.add(vault_id)

        entity_id_map: dict[str, str] = {}
        existing_entities = self.db.list_all_entities()
        entity_by_id = {entity.entity_id: entity for entity in existing_entities}
        entity_by_name = {
            (entity.vault_id, entity.canonical_name.casefold()): entity
            for entity in existing_entities
        }

        for entity in entities:
            self.db.ensure_vault(entity.vault_id)
            if entity.vault_id not in existing_vaults:
                stats["vaults"] += 1
                existing_vaults.add(entity.vault_id)
            by_id = entity_by_id.get(entity.entity_id)
            by_name = entity_by_name.get(
                (entity.vault_id, entity.canonical_name.casefold())
            )
            if by_id is not None:
                entity_id_map[entity.entity_id] = by_id.entity_id
                if merge_strategy == "skip_existing":
                    stats["skipped"] += 1
                else:
                    self.db.import_entity_record(entity, overwrite=True)
                    refreshed = self.db.get_entity(entity.entity_id)
                    if refreshed is not None:
                        entity_by_id[refreshed.entity_id] = refreshed
                        entity_by_name[
                            (refreshed.vault_id, refreshed.canonical_name.casefold())
                        ] = refreshed
                continue
            if by_name is not None:
                entity_id_map[entity.entity_id] = by_name.entity_id
                if merge_strategy == "skip_existing":
                    stats["skipped"] += 1
                else:
                    aliases = sorted(set(by_name.aliases) | set(entity.aliases))
                    refreshed = self.db.upsert_entity(
                        vault_id=by_name.vault_id,
                        canonical_name=by_name.canonical_name,
                        aliases=aliases,
                        entity_type=entity.entity_type or by_name.entity_type,
                    )
                    entity_by_id[refreshed.entity_id] = refreshed
                    entity_by_name[
                        (refreshed.vault_id, refreshed.canonical_name.casefold())
                    ] = refreshed
                continue

            inserted = self.db.import_entity_record(entity, overwrite=False)
            entity_id_map[entity.entity_id] = entity.entity_id
            if inserted:
                stats["entities"] += 1
            entity_by_id[entity.entity_id] = entity
            entity_by_name[
                (entity.vault_id, entity.canonical_name.casefold())
            ] = entity

        modified_memory_ids: set[str] = set()
        available_memory_ids: set[str] = set()
        desired_superseded_by = {
            item.memory_id: item.superseded_by
            for item in memories
            if item.superseded_by is not None
        }
        for item in memories:
            self.db.ensure_vault(item.vault_id)
            if item.vault_id not in existing_vaults:
                stats["vaults"] += 1
                existing_vaults.add(item.vault_id)
            existing_memory = self.db.get_memory(item.memory_id)
            if existing_memory is not None:
                available_memory_ids.add(existing_memory.memory_id)
                if merge_strategy == "skip_existing":
                    stats["skipped"] += 1
                    continue
            # Insert/update without the FK pointer first; it is restored after
            # every memory row exists so forward references never crash import.
            item_to_insert = (
                item.model_copy(update={"superseded_by": None})
                if item.superseded_by is not None
                else item
            )
            if existing_memory is not None:
                overwritten = self.db.overwrite_memory_import(item_to_insert)
                if not overwritten:
                    self.db.insert_memory(item_to_insert)
            else:
                self.db.insert_memory(item_to_insert)
            available_memory_ids.add(item.memory_id)
            modified_memory_ids.add(item.memory_id)
            stats["memories"] += 1

        # Restore only FK-valid superseded_by pointers. Missing targets are
        # deliberately normalized to NULL rather than aborting the whole import.
        for memory_id, target_id in desired_superseded_by.items():
            if memory_id in modified_memory_ids and self.db.get_memory(target_id) is not None:
                self.db.set_memory_superseded_by(memory_id, target_id)

        # MemoryEntities: preserve exact exported IDs where possible, and map a
        # re-used canonical entity to its already-existing destination ID.
        pending_entity_links: dict[str, set[str]] = {}
        for association in memory_entity_records:
            if not isinstance(association, dict):
                raise ValueError("Each memory_entities[] entry must be an object")
            memory_id = str(association.get("memory_id", ""))
            entity_id = str(association.get("entity_id", ""))
            mapped_entity = entity_id_map.get(entity_id, entity_id)
            if (
                memory_id in modified_memory_ids
                and memory_id in available_memory_ids
                and mapped_entity in entity_by_id
            ):
                pending_entity_links.setdefault(memory_id, set()).add(mapped_entity)

        # Also accept the MemoryItem.entities convenience field from older exports.
        for item in memories:
            if item.memory_id not in modified_memory_ids or not item.entities:
                continue
            for canonical in item.entities:
                entity = entity_by_name.get((item.vault_id, canonical.casefold()))
                if entity is not None:
                    pending_entity_links.setdefault(item.memory_id, set()).add(entity.entity_id)

        for memory_id, entity_ids in pending_entity_links.items():
            self.db.attach_entities(memory_id, sorted(entity_ids))

        existing_links = {
            (
                link["source_id"],
                link["target_id"],
                link["relation_type"],
            )
            for link in self.db.list_all_links()
        }
        for link in link_records:
            if not isinstance(link, dict):
                raise ValueError("Each links[] entry must be an object")
            source_id = str(link.get("source_id", ""))
            target_id = str(link.get("target_id", ""))
            relation_type = str(link.get("relation_type") or "related_to")
            if not source_id or not target_id or source_id == target_id:
                stats["skipped"] += 1
                continue
            if self.db.get_memory(source_id) is None or self.db.get_memory(target_id) is None:
                stats["skipped"] += 1
                continue
            try:
                strength = float(link.get("strength", 0.8))
            except (TypeError, ValueError):
                strength = 0.8
            key = (source_id, target_id, relation_type)
            if key in existing_links:
                if merge_strategy == "skip_existing":
                    stats["skipped"] += 1
                    continue
            self.db.add_link(
                source_id,
                target_id,
                relation_type=relation_type,
                strength=strength,
            )
            if key not in existing_links:
                stats["links"] += 1
            existing_links.add(key)
        return stats

    def import_jsonl(
        self,
        jsonl_str: str,
        merge_strategy: Literal["skip_existing", "overwrite"] = "skip_existing",
    ) -> dict[str, int]:
        """Import portable line-delimited rule records (JSONL) into SQLite.

        Each non-empty line must be a JSON object with at least ``content``.
        Optional fields: ``id``, ``vault_id``, ``memory_type``, ``privacy_level``,
        ``context_scope``, ``is_pinned``, ``confidence``, ``ttl_hours``,
        ``entities`` (list[str]), ``aliases`` (list[str] | dict[str, list[str]]),
        and ``replaces`` (previous rule ``id`` or ``list[str]`` of rule ``id``s in the same batch or DB).
        """
        if merge_strategy not in {"skip_existing", "overwrite"}:
            raise ValueError(f"Unsupported merge_strategy: {merge_strategy}")

        records: list[dict[str, Any]] = []
        for lineno, raw_line in enumerate(jsonl_str.splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at line {lineno}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"JSONL line {lineno} must be a JSON object")
            content = str(obj.get("content") or "").strip()
            if not content:
                raise ValueError(f"JSONL line {lineno} requires non-empty content")
            records.append(obj)

        stats = {
            "vaults": 0,
            "entities": 0,
            "memories": 0,
            "links": 0,
            "skipped": 0,
        }
        if not records:
            return stats

        with self.db.transaction():
            existing_vaults = {row["vault_id"] for row in self.db.list_vaults()}
            existing_entities_by_key = {
                (e.vault_id, e.canonical_name.casefold()): e
                for e in self.db.list_all_entities()
            }
            existing_memories = self.db.list_all_memories()
            existing_by_rule_id: dict[str, MemoryItem] = {}
            existing_by_vault_content: dict[tuple[str, str], MemoryItem] = {}
            for mem in existing_memories:
                if mem.write_reason.startswith("import:jsonl:"):
                    rule_key = mem.write_reason[len("import:jsonl:") :].strip()
                    if rule_key:
                        existing_by_rule_id[rule_key] = mem
                if mem.status == MemoryStatus.ACTIVE and mem.valid_to is None:
                    existing_by_vault_content[(mem.vault_id, mem.content.strip())] = mem

            batch_rule_to_memory: dict[str, MemoryItem] = {}
            for rec in records:
                vault_id = str(rec.get("vault_id") or "work").strip().strip("/") or "work"
                self.db.ensure_vault(vault_id)
                if vault_id not in existing_vaults:
                    stats["vaults"] += 1
                    existing_vaults.add(vault_id)

                content = str(rec["content"]).strip()
                rule_id = str(rec.get("id") or "").strip()
                memory_type = MemoryType(str(rec.get("memory_type") or "semantic"))
                privacy_level = PrivacyLevel(str(rec.get("privacy_level") or "normal"))
                context_scope = str(rec.get("context_scope") or "").strip()
                is_pinned = bool(rec.get("is_pinned", False))
                confidence = max(0.0, min(1.0, float(rec.get("confidence", 0.85))))
                ttl_hours_raw = rec.get("ttl_hours")
                ttl_expires_at: str | None = None
                if ttl_hours_raw is not None:
                    ttl_val = float(ttl_hours_raw)
                    if ttl_val < 0:
                        raise ValueError("ttl_hours must be >= 0")
                    ttl_expires_at = (
                        datetime.now(timezone.utc) + timedelta(hours=ttl_val)
                    ).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

                existing_match: MemoryItem | None = None
                if rule_id and rule_id in existing_by_rule_id:
                    existing_match = existing_by_rule_id[rule_id]
                elif (vault_id, content) in existing_by_vault_content:
                    existing_match = existing_by_vault_content[(vault_id, content)]

                if existing_match is not None and merge_strategy == "skip_existing":
                    stats["skipped"] += 1
                    if rule_id:
                        batch_rule_to_memory[rule_id] = existing_match
                    continue

                raw_entities = rec.get("entities") or []
                raw_aliases = rec.get("aliases") or []
                entity_ids: list[str] = []
                if isinstance(raw_entities, list):
                    for idx, name_raw in enumerate(raw_entities):
                        cname = str(name_raw or "").strip()
                        if not cname:
                            continue
                        if isinstance(raw_aliases, dict):
                            alias_list = [
                                str(a).strip()
                                for a in (raw_aliases.get(cname) or [])
                                if str(a).strip()
                            ]
                        elif isinstance(raw_aliases, list) and idx == 0:
                            alias_list = [str(a).strip() for a in raw_aliases if str(a).strip()]
                        else:
                            alias_list = []
                        key = (vault_id, cname.casefold())
                        is_new_entity = key not in existing_entities_by_key
                        ent = self.db.upsert_entity(
                            vault_id=vault_id,
                            canonical_name=cname,
                            aliases=alias_list,
                            entity_type=str(rec.get("entity_type") or "other"),
                        )
                        existing_entities_by_key[key] = ent
                        if is_new_entity:
                            stats["entities"] += 1
                        if ent.entity_id not in entity_ids:
                            entity_ids.append(ent.entity_id)

                now = utc_now_iso()
                write_reason = f"import:jsonl:{rule_id}" if rule_id else "import:jsonl"
                raw_replaces = rec.get("replaces")
                if isinstance(raw_replaces, list):
                    replaces_ids = [str(x or "").strip() for x in raw_replaces if str(x or "").strip()]
                elif raw_replaces:
                    replaces_ids = [str(raw_replaces).strip()]
                else:
                    replaces_ids = []
                active_replace_targets: list[MemoryItem] = []
                seen_replace_mids: set[str] = set()
                for rid in replaces_ids:
                    cand = batch_rule_to_memory.get(rid) or existing_by_rule_id.get(rid)
                    if (
                        cand is not None
                        and cand.memory_id not in seen_replace_mids
                        and cand.status == MemoryStatus.ACTIVE
                        and cand.valid_to is None
                    ):
                        active_replace_targets.append(cand)
                        seen_replace_mids.add(cand.memory_id)

                if existing_match is not None and merge_strategy == "overwrite":
                    updated_item = existing_match.model_copy(
                        update={
                            "vault_id": vault_id,
                            "memory_type": memory_type,
                            "privacy_level": privacy_level,
                            "content": content,
                            "context_scope": context_scope,
                            "is_pinned": is_pinned,
                            "confidence": confidence,
                            "ttl_expires_at": ttl_expires_at,
                            "write_reason": write_reason,
                            "updated_at": now,
                            "last_validated_at": now,
                        }
                    )
                    self.db.overwrite_memory_import(updated_item)
                    if entity_ids:
                        self.db.attach_entities(updated_item.memory_id, entity_ids)
                    stored = self.db.get_memory(updated_item.memory_id) or updated_item
                elif active_replace_targets:
                    new_item = MemoryItem(
                        vault_id=vault_id,
                        memory_type=memory_type,
                        privacy_level=privacy_level,
                        status=MemoryStatus.ACTIVE,
                        content=content,
                        context_scope=context_scope,
                        is_pinned=is_pinned,
                        confidence=confidence,
                        ttl_expires_at=ttl_expires_at,
                        write_reason=write_reason,
                        valid_from=now,
                        last_validated_at=now,
                        created_at=now,
                        updated_at=now,
                    )
                    stored = self.db.supersede_memory(
                        active_replace_targets[0].memory_id, new_item, entity_ids=entity_ids
                    )
                    for extra_old in active_replace_targets[1:]:
                        self.db.set_memory_superseded_by(extra_old.memory_id, stored.memory_id)
                        self.db._conn.execute(
                            "UPDATE memories SET status = ?, valid_to = ?, updated_at = ? WHERE memory_id = ?",
                            (MemoryStatus.DEPRECATED.value, now, now, extra_old.memory_id),
                        )
                else:
                    new_item = MemoryItem(
                        vault_id=vault_id,
                        memory_type=memory_type,
                        privacy_level=privacy_level,
                        status=MemoryStatus.ACTIVE,
                        content=content,
                        context_scope=context_scope,
                        is_pinned=is_pinned,
                        confidence=confidence,
                        ttl_expires_at=ttl_expires_at,
                        write_reason=write_reason,
                        valid_from=now,
                        last_validated_at=now,
                        created_at=now,
                        updated_at=now,
                    )
                    stored = self.db.insert_memory(new_item, entity_ids=entity_ids)

                stats["memories"] += 1
                if rule_id:
                    batch_rule_to_memory[rule_id] = stored
                    existing_by_rule_id[rule_id] = stored
                existing_by_vault_content[(vault_id, content)] = stored

        if stats["memories"] > 0 and self.sdk.embedder is not None and self.sdk.vector_index is not None:
            self.sdk.rebuild_vectors()

        return stats


__all__ = ["GovernanceService", "rank_pin_candidates"]
