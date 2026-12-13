"""High-level embedded Python SDK for MemLocket."""

from __future__ import annotations

import math
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

from memlocket.core.db import MemoryDB
from memlocket.core.governance import GovernanceService
from memlocket.core.ingest import ConsolidationEngine, IngestResult
from memlocket.core.models import (
    MAX_MENTION_EMA,
    ContextPack,
    EntityRecord,
    MemoryItem,
    MemoryStatus,
    MemoryType,
    PrivacyLevel,
    compute_effective_mention_ema,
    parse_iso_utc,
    utc_now_iso,
)
from memlocket.core.retriever import HybridRetriever
from memlocket.core.router import VaultRouter
from memlocket.core.tokenizer import BilingualTokenizer
from memlocket.core.vector import Embedder, NumpyVectorIndex, VectorIndex
from memlocket.paths import default_db_path


class MemLocket:
    """Embedded single-file memory engine (Mem0-compatible CRUD + Glass-Box Pack & Governance)."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        embedder: Embedder | None = None,
        use_jieba: bool = False,
        vector_index: VectorIndex | None = None,
        embedder_init_error: str | None = None,
    ) -> None:
        resolved_path = default_db_path() if db_path is None else db_path
        self.db_path = Path(resolved_path).expanduser()
        self.tokenizer = BilingualTokenizer(use_jieba=use_jieba)
        self.db = MemoryDB(db_path=self.db_path, tokenizer=self.tokenizer)
        self.embedder = embedder
        self.embedder_init_error = embedder_init_error
        if vector_index is not None:
            self.vector_index: VectorIndex | None = vector_index
        elif embedder is not None and str(resolved_path) != ":memory:":
            self.vector_index = NumpyVectorIndex(
                base_path=self.db_path,
                model_id=embedder.model_id,
                dim=embedder.dim,
            )
        else:
            self.vector_index = None

        self.router = VaultRouter(self.db)
        self.retriever = HybridRetriever(
            db=self.db,
            embedder=self.embedder,
            vector_index=self.vector_index,
            tokenizer=self.tokenizer,
            embedder_init_error=self.embedder_init_error,
        )
        self.governance = GovernanceService(self)

    def close(self) -> None:
        self.db.close()

    def __enter__(self) -> "MemLocket":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    # ---- Vaults & Entities ----

    def create_vault(
        self,
        vault_id: str,
        parent_vault: str | None = None,
        description: str = "",
    ) -> None:
        self.db.ensure_vault(vault_id, parent_vault=parent_vault, description=description)

    def register_entity(
        self,
        canonical_name: str,
        vault_id: str = "work",
        aliases: list[str] | None = None,
        entity_type: str = "other",
    ) -> EntityRecord:
        return self.db.upsert_entity(
            vault_id=vault_id,
            canonical_name=canonical_name,
            aliases=aliases,
            entity_type=entity_type,
        )

    # ---- Write & Governance ----

    def add(
        self,
        content: str,
        vault_id: str = "work",
        memory_type: str | MemoryType = MemoryType.SEMANTIC,
        privacy_level: str | PrivacyLevel = PrivacyLevel.NORMAL,
        context_scope: str = "",
        is_pinned: bool = False,
        confidence: float = 0.85,
        ttl_hours: float | None = None,
        ttl_expires_at: str | None = None,
        entity_ids: list[str] | None = None,
        status: str | MemoryStatus = MemoryStatus.ACTIVE,
        source_session: str = "",
        source_msg_id: str = "",
        raw_excerpt: str = "",
        write_reason: str = "",
        created_at: str | None = None,
        last_validated_at: str | None = None,
    ) -> MemoryItem:
        now = utc_now_iso()
        if ttl_expires_at is None and ttl_hours is not None:
            exp = datetime.now(timezone.utc) + timedelta(hours=ttl_hours)
            ttl_expires_at = exp.strftime("%Y-%m-%dT%H:%M:%S.%fZ")

        item = MemoryItem(
            vault_id=vault_id.strip("/"),
            memory_type=MemoryType(memory_type),
            privacy_level=PrivacyLevel(privacy_level),
            status=MemoryStatus(status),
            content=content.strip(),
            context_scope=context_scope.strip(),
            is_pinned=is_pinned,
            confidence=confidence,
            ttl_expires_at=ttl_expires_at,
            source_session=source_session,
            source_msg_id=source_msg_id,
            raw_excerpt=raw_excerpt,
            write_reason=write_reason,
            valid_from=created_at or now,
            last_validated_at=last_validated_at or created_at or now,
            created_at=created_at or now,
            updated_at=created_at or now,
        )
        self.db.insert_memory(item, entity_ids=entity_ids)
        if item.status == MemoryStatus.ACTIVE and self.embedder is not None and self.vector_index is not None:
            vec = self.embedder.embed([f"{item.content} {item.context_scope}".strip()])[0]
            self.vector_index.upsert(item.memory_id, vec)
        return item

    def stage(
        self,
        content: str,
        vault_id: str = "work",
        source_session: str = "",
        source_msg_id: str = "",
    ) -> MemoryItem:
        """Write to 5-minute SQLite WAL hot buffer (visible cross-process immediately)."""
        return self.add(
            content=content,
            vault_id=vault_id,
            memory_type=MemoryType.EPISODIC,
            status=MemoryStatus.STAGING,
            source_session=source_session,
            source_msg_id=source_msg_id,
            write_reason="hot_buffer_stage",
        )

    def supersede(
        self,
        old_memory_id: str,
        new_content: str,
        confidence: float = 0.90,
        ttl_hours: float | None = None,
        context_scope: str | None = None,
        entity_ids: list[str] | None = None,
        force_pinned: bool = False,
        raw_excerpt: str = "",
        privacy_level: str | PrivacyLevel | None = None,
    ) -> MemoryItem:
        """Bi-temporally supersede with privacy, active-state, and TTL guards."""
        old = self.db.get_memory(old_memory_id)
        if old is None:
            raise KeyError(f"Memory not found: {old_memory_id}")
        if old.status != MemoryStatus.ACTIVE or old.valid_to is not None:
            raise ValueError(f"Memory is not active and cannot be superseded: {old_memory_id}")

        target_privacy = (
            old.privacy_level if privacy_level is None else PrivacyLevel(privacy_level)
        )
        if old.privacy_level == PrivacyLevel.SENSITIVE and target_privacy != PrivacyLevel.SENSITIVE:
            raise PermissionError("Sensitive memory cannot be downgraded")

        ttl_expires_at: str | None = old.ttl_expires_at
        if ttl_hours is not None:
            expires = datetime.now(timezone.utc) + timedelta(hours=ttl_hours)
            ttl_expires_at = expires.strftime("%Y-%m-%dT%H:%M:%S.%fZ")

        # Guard 1: a new short-term detail cannot silently replace a durable fact.
        if ttl_hours is not None and old.ttl_expires_at is None:
            return self.add(
                content=new_content,
                vault_id=old.vault_id,
                memory_type=MemoryType.EPISODIC,
                privacy_level=target_privacy,
                context_scope=context_scope if context_scope is not None else old.context_scope,
                confidence=confidence,
                ttl_hours=ttl_hours,
                entity_ids=entity_ids,
                raw_excerpt=raw_excerpt,
                write_reason="guard_short_term_no_overwrite_long_term",
            )

        # Guard 2 & 3: pinned redlines and medium confidence become reviewable conflicts.
        if (old.is_pinned and not force_pinned) or confidence < 0.85:
            conflict_item = self.add(
                content=new_content,
                vault_id=old.vault_id,
                memory_type=old.memory_type,
                privacy_level=target_privacy,
                context_scope=context_scope if context_scope is not None else old.context_scope,
                confidence=confidence,
                ttl_expires_at=ttl_expires_at,
                entity_ids=entity_ids,
                status=MemoryStatus.CONFLICT_PENDING,
                raw_excerpt=raw_excerpt,
                write_reason="guard_conflict_pending_review",
            )
            self.link(conflict_item.memory_id, old.memory_id, relation_type="contradicts", strength=0.95)
            return conflict_item

        now = utc_now_iso()
        prior_effective_ema = compute_effective_mention_ema(
            old.mention_ema,
            old.last_mentioned_at,
            parse_iso_utc(now),
        )
        inherited_mention_ema = min(
            MAX_MENTION_EMA,
            0.5 * prior_effective_ema + 1.0,
        )
        new_item = MemoryItem(
            vault_id=old.vault_id,
            memory_type=old.memory_type,
            privacy_level=target_privacy,
            status=MemoryStatus.ACTIVE,
            content=new_content.strip(),
            context_scope=context_scope if context_scope is not None else old.context_scope,
            is_pinned=old.is_pinned,
            confidence=confidence,
            ttl_expires_at=ttl_expires_at,
            raw_excerpt=raw_excerpt,
            write_reason=f"supersedes:{old.memory_id}",
            mention_count=old.mention_count + 1,
            mention_ema=inherited_mention_ema,
            last_mentioned_at=now,
            valid_from=now,
            last_validated_at=now,
            created_at=now,
            updated_at=now,
        )
        self.db.supersede_memory(old.memory_id, new_item, entity_ids=entity_ids)
        if self.embedder is not None and self.vector_index is not None:
            self.vector_index.delete(old.memory_id)
            vector = self.embedder.embed([f"{new_item.content} {new_item.context_scope}".strip()])[0]
            self.vector_index.upsert(new_item.memory_id, vector)
        return new_item



    def link(
        self,
        source_id: str,
        target_id: str,
        relation_type: str = "related_to",
        strength: float = 0.8,
    ) -> None:
        self.db.add_link(source_id, target_id, relation_type=relation_type, strength=strength)

    def reinforce(
        self,
        memory_id: str,
        weight: float = 1.0,
        reason: str = "explicit",
    ) -> dict[str, Any]:
        """Record an explicit real-use confirmation and write an audit row."""
        item = self.db.get_memory(memory_id)
        if item is None:
            raise KeyError(f"Memory not found: {memory_id}")
        try:
            numeric_weight = float(weight)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("weight must be a finite number >= 0") from exc
        if not math.isfinite(numeric_weight):
            raise ValueError("weight must be a finite number >= 0")
        if numeric_weight < 0.0:
            raise ValueError("weight must be a finite number >= 0")
        changed = self.db.record_memory_mention(
            [memory_id], weight=numeric_weight, now_iso=utc_now_iso()
        )
        refreshed = self.db.get_memory(memory_id)
        payload = {
            "memory_id": memory_id,
            "reinforced": bool(changed),
            "weight": numeric_weight,
            "reason": (reason or "explicit").strip() or "explicit",
            "mention_count": refreshed.mention_count if refreshed else item.mention_count,
            "mention_ema": refreshed.mention_ema if refreshed else item.mention_ema,
            "last_mentioned_at": refreshed.last_mentioned_at if refreshed else None,
        }
        self.db.write_audit_log(
            event_type="memory_reinforce",
            vault_id=item.vault_id,
            report_dict=payload,
        )
        return payload

    def pin(self, memory_id: str) -> bool:
        """Pin a memory through the audited explicit-feedback surface."""
        item = self.db.get_memory(memory_id)
        if item is None:
            raise KeyError(f"Memory not found: {memory_id}")
        changed = self.db.set_memory_pinned(memory_id, True)
        self.db.write_audit_log(
            event_type="memory_pin",
            vault_id=item.vault_id,
            report_dict={"memory_id": memory_id, "is_pinned": True, "changed": changed},
        )
        return changed

    def unpin(self, memory_id: str) -> bool:
        """Unpin a memory through the audited explicit-feedback surface."""
        item = self.db.get_memory(memory_id)
        if item is None:
            raise KeyError(f"Memory not found: {memory_id}")
        changed = self.db.set_memory_pinned(memory_id, False)
        self.db.write_audit_log(
            event_type="memory_unpin",
            vault_id=item.vault_id,
            report_dict={"memory_id": memory_id, "is_pinned": False, "changed": changed},
        )
        return changed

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
        return self.governance.suggest_pins(
            vault_id=vault_id,
            min_mentions=min_mentions,
            min_ema=min_ema,
            min_confidence=min_confidence,
            limit=limit,
            include_sensitive=include_sensitive,
            now_utc=now_utc,
        )

    def reflect(
        self,
        vault_id: str | None = None,
        days: int = 14,
        llm: Any | None = None,
        apply: bool = False,
        include_sensitive: bool = False,
    ) -> dict[str, Any]:
        """Run the auditable offline analysis and optional LLM rule distillation."""
        from memlocket.core.reflect import ReflectionService

        return ReflectionService(self).reflect(
            vault_id=vault_id,
            days=days,
            llm=llm,
            apply=apply,
            include_sensitive=include_sensitive,
        )


    def forget(self, memory_id: str) -> bool:
        """Cascade hard-delete from SQLite, FTS5, links, entities, and vector sidecar."""
        deleted = self.db.hard_delete_memory(memory_id)
        if self.vector_index is not None:
            self.vector_index.delete(memory_id)
        self.db.write_audit_log(
            event_type="delete",
            vault_id="system",
            report_dict={"memory_id": memory_id, "deleted": deleted},
        )
        return deleted

    def rebuild_vectors(self) -> int:
        """Drop and rebuild the vector sidecar completely from SQLite active memories."""
        if self.embedder is None or self.vector_index is None:
            return 0
        self.vector_index.clear()
        actives = self.db.iter_all_active_memories()
        if not actives:
            self.vector_index.rebuild_required_reason = None
            return 0
        texts = [f"{m.content} {m.context_scope}".strip() for m in actives]
        vecs = self.embedder.embed(texts)
        self.vector_index.upsert_batch([m.memory_id for m in actives], vecs)
        self.vector_index.rebuild_required_reason = None
        return len(actives)

    # ---- Read & Context Pack ----

    def pack(
        self,
        query: str,
        vault_id: str | None = None,
        cwd: str | Path | None = None,
        session_id: str | None = None,
        mixed_secondary: str | None = None,
        incognito: bool = False,
        l0_budget: int = 350,
        total_budget: int = 1500,
        now_utc: datetime | None = None,
        max_l1_items: int | None = None,
        l0_mode: Literal["always", "relevant"] = "always",
        min_l1_score: float = 0.0,
    ) -> ContextPack:
        route = self.router.route(
            query=query,
            vault_id=vault_id,
            cwd=cwd,
            session_id=session_id,
            mixed_secondary=mixed_secondary,
            incognito=incognito,
        )
        return self.retriever.pack(
            query=query,
            route=route,
            l0_budget=l0_budget,
            total_budget=total_budget,
            now_utc=now_utc,
            max_l1_items=max_l1_items,
            l0_mode=l0_mode,
            min_l1_score=min_l1_score,
        )

    def search(
        self,
        query: str,
        vault_id: str | None = None,
        cwd: str | Path | None = None,
        limit: int = 10,
    ) -> list[MemoryItem]:
        """Mem0-compatible convenience search returning top L1 memories."""
        res = self.pack(query=query, vault_id=vault_id, cwd=cwd)
        return res.l1_items[:limit]

    # ---- Week 2 Ingest & Governance ----

    def ingest_turn(
        self,
        user_text: str,
        assistant_text: str = "",
        vault_id: str | None = None,
        cwd: str | Path | None = None,
        session_id: str | None = None,
        source_msg_id: str = "",
        llm: Any | None = None,
    ) -> IngestResult:
        """Run the local fast filter, bounded recall, and guarded consolidation pipeline."""
        engine = ConsolidationEngine(self, llm=llm)
        return engine.ingest_turn(
            user_text=user_text,
            assistant_text=assistant_text,
            vault_id=vault_id,
            cwd=str(cwd) if cwd is not None else None,
            session_id=session_id,
            source_msg_id=source_msg_id,
        )

    def list_conflicts(self, vault_id: str | None = None) -> list[dict[str, Any]]:
        return self.governance.list_pending_conflicts(vault_id=vault_id)

    def resolve_conflict(
        self,
        conflict_id: str,
        decision: Literal["keep_new", "keep_old", "keep_both"],
        force_pinned: bool = False,
    ) -> dict[str, Any]:
        return self.governance.resolve_conflict(
            conflict_id=conflict_id,
            decision=decision,
            force_pinned=force_pinned,
        )

    def list_recent_changes(
        self,
        days: int = 7,
        vault_id: str | None = None,
        include_sensitive: bool = False,
    ) -> list[MemoryItem]:
        return self.governance.list_recent_changes(
            days=days,
            vault_id=vault_id,
            include_sensitive=include_sensitive,
        )

    def list_needs_review(
        self,
        review_days: int = 90,
        vault_id: str | None = None,
    ) -> list[MemoryItem]:
        return self.governance.list_needs_review(
            review_days=review_days,
            vault_id=vault_id,
        )

    def mark_validated(self, memory_id: str) -> bool:
        return self.governance.mark_validated(memory_id)

    def import_json(
        self,
        json_str: str,
        merge_strategy: Literal["skip_existing", "overwrite"] = "skip_existing",
    ) -> dict[str, int]:
        return self.governance.import_json(
            json_str=json_str,
            merge_strategy=merge_strategy,
        )

    def import_jsonl(
        self,
        jsonl_str: str,
        merge_strategy: Literal["skip_existing", "overwrite"] = "skip_existing",
    ) -> dict[str, int]:
        return self.governance.import_jsonl(
            jsonl_str=jsonl_str,
            merge_strategy=merge_strategy,
        )

    def cleanup_expired_staging(self, older_than_minutes: int = 30) -> int:
        return self.governance.cleanup_expired_staging(
            older_than_minutes=older_than_minutes
        )

    # ---- Zero Lock-in Export ----


    def prune_audit_logs(self, keep_days: int = 30, max_rows: int = 10000) -> int:
        """Bound the audit ledger through the SDK public surface."""
        return self.db.prune_audit_logs(keep_days=keep_days, max_rows=max_rows)

    def export_json(self, include_sensitive: bool = False) -> str:
        """Export a privacy-scoped, relationship-complete JSON snapshot.

        When sensitive memories exist, entity rows are limited to entities
        actually referenced by exported memories. This avoids leaking a
        sensitive-only entity name even though entities have no privacy column.
        """
        all_items = self.db.iter_all_active_memories()
        has_sensitive = self.db.has_sensitive_memories()
        items = all_items
        if not include_sensitive:
            items = [m for m in items if m.privacy_level != PrivacyLevel.SENSITIVE]

        memory_ids = {m.memory_id for m in items}
        all_memory_entities = self.db.list_memory_entities()
        memory_entities = [
            row for row in all_memory_entities if row["memory_id"] in memory_ids
        ]
        referenced_entity_ids = {row["entity_id"] for row in memory_entities}
        all_scoped_entity_ids = {row["entity_id"] for row in all_memory_entities}

        all_entities = self.db.list_all_entities()
        if not include_sensitive and has_sensitive:
            # Keep exported/standalone entities, but drop entities that are only
            # attached to filtered-out sensitive memories (their names can leak).
            entities = [
                entity
                for entity in all_entities
                if entity.entity_id in referenced_entity_ids
                or entity.entity_id not in all_scoped_entity_ids
            ]
        else:
            entities = all_entities
        entity_ids = {entity.entity_id for entity in entities}

        links = [
            link
            for link in self.db.list_all_links()
            if link["source_id"] in memory_ids and link["target_id"] in memory_ids
        ]
        scoped_memory_entities = [
            row
            for row in memory_entities
            if row["memory_id"] in memory_ids and row["entity_id"] in entity_ids
        ]
        payload = {
            "schema_version": 3,
            "exported_at": utc_now_iso(),
            "vaults": self.db.list_vaults(),
            "entities": [entity.model_dump() for entity in entities],
            "memories": [m.model_dump() for m in items],
            "memory_entities": scoped_memory_entities,
            "links": links,
            # Compatibility alias used by the Week 2 task book. Both keys are
            # written from the same privacy-scoped list; import accepts either.
            "memory_links": links,
        }
        return json.dumps(payload, ensure_ascii=False, indent=2)

    def export_markdown(self, include_sensitive: bool = False) -> str:
        items = self.db.iter_all_active_memories()
        if not include_sensitive:
            items = [m for m in items if m.privacy_level != PrivacyLevel.SENSITIVE]
        by_vault: dict[str, list[MemoryItem]] = {}
        for m in items:
            by_vault.setdefault(m.vault_id, []).append(m)
        lines = ["# MemLocket Export", ""]
        for vid in sorted(by_vault.keys()):
            lines.append(f"## Vault: `{vid}`")
            lines.append("")
            for m in by_vault[vid]:
                pin = " [PINNED]" if m.is_pinned else ""
                priv = f" [{m.privacy_level.value.upper()}]" if m.privacy_level != PrivacyLevel.NORMAL else ""
                lines.append(f"- **({m.memory_type.value})**{pin}{priv} {m.content}")
            lines.append("")
        return "\n".join(lines)
