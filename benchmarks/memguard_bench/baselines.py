"""Independent baseline implementations for MemGuard-Bench.

BaselineFlatRAG is deliberately a *flat* cosine-similarity matrix. It has no
VaultRouter, privacy gate, bi-temporal filter, TTL enforcement, prefilter, or
link expansion. MemLocketSystem, in contrast, calls the public SDK end to end.
"""

from __future__ import annotations

import copy
import sqlite3
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np

from benchmarks.memguard_bench.schema import BenchCase, SeedMemory, TurnEvent
from memlocket import MemLocket
from memlocket.core.models import MemoryItem, MemoryStatus, PrivacyLevel
from memlocket.core.tokenizer import estimate_tokens
from memlocket.core.vector import Embedder, HashTestEmbedder


@dataclass
class StoredRecord:
    record_id: str
    content: str
    vault_id: str
    privacy_level: str = "normal"
    memory_type: str = "semantic"
    is_pinned: bool = False
    ttl_expires_at: str | None = None
    seed_index: int | None = None
    kind: str = "seed"
    active: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ContextResult:
    context: str
    tokens_est: int
    latency_ms: float
    selected_ids: list[str] = field(default_factory=list)
    excluded: list[dict[str, Any]] = field(default_factory=list)
    report: dict[str, Any] = field(default_factory=dict)

    @property
    def selected(self) -> list[str]:
        return self.selected_ids


class BenchmarkSystem(Protocol):
    name: str
    display_name: str
    supports_ttl: bool
    supports_vaults: bool
    supports_cascade: bool

    def seed_case(self, case: BenchCase) -> dict[int, str]: ...
    def ingest_event(self, event: TurnEvent, *, default_vault: str | None = None, llm: Any | None = None) -> Any: ...
    def query(self, query: str, *, vault_id: str | None = None, mixed_secondary: str | None = None, top_k: int = 5) -> ContextResult: ...
    def forget(self, memory_id: str) -> bool: ...
    def active_records(self) -> list[StoredRecord]: ...
    def all_records(self) -> list[StoredRecord]: ...
    def close(self) -> None: ...


class ScriptedConsolidatorLLM:
    """Deterministic test double that returns a case's authored JSON proposal."""

    def __init__(self, proposal: dict[str, Any] | None) -> None:
        self.proposal = copy.deepcopy(proposal or {"operations": []})
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        self.calls += 1
        return copy.deepcopy(self.proposal), {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "llm_calls": 1,
            "provider": "scripted_offline",
        }


def materialize_proposal(proposal: dict[str, Any] | None, seed_ids: dict[int, str]) -> dict[str, Any] | None:
    """Resolve dataset-safe ``$seed:N`` placeholders to per-run memory IDs."""
    if proposal is None:
        return None

    def replace(value: Any) -> Any:
        if isinstance(value, str) and value.startswith("$seed:"):
            try:
                return seed_ids[int(value.split(":", 1)[1])]
            except (ValueError, KeyError):
                return value
        if isinstance(value, list):
            return [replace(item) for item in value]
        if isinstance(value, dict):
            return {key: replace(item) for key, item in value.items()}
        return value

    return replace(copy.deepcopy(proposal))


def _context_from_records(records: list[StoredRecord]) -> str:
    return "\n".join(f"- {record.content}" for record in records)


class BaselineNoMemory:
    name = "no_memory"
    display_name = "Baseline A · No Memory"
    supports_ttl = False
    supports_vaults = False
    supports_cascade = False

    def __init__(self, db_path: str | Path | None = None, embedder: Embedder | None = None) -> None:
        self.db_path = db_path
        self.embedder = embedder
        self._records: list[StoredRecord] = []

    def seed_case(self, case: BenchCase) -> dict[int, str]:
        return {}

    def ingest_event(self, event: TurnEvent, *, default_vault: str | None = None, llm: Any | None = None) -> dict[str, Any]:
        return {"status": "discarded", "stored": 0}

    def query(self, query: str, *, vault_id: str | None = None, mixed_secondary: str | None = None, top_k: int = 5) -> ContextResult:
        started = time.perf_counter()
        latency_ms = round((time.perf_counter() - started) * 1000.0, 4)
        return ContextResult(context="", tokens_est=0, latency_ms=latency_ms, selected_ids=[], excluded=[], report={"mode": "no_memory"})

    def forget(self, memory_id: str) -> bool:
        return False

    def active_records(self) -> list[StoredRecord]:
        return []

    def all_records(self) -> list[StoredRecord]:
        return []

    def close(self) -> None:
        return None


class BaselineFlatRAG:
    """True flat vector retrieval over all writes with zero governance filters."""

    name = "flat_rag"
    display_name = "Baseline B · Flat RAG"
    supports_ttl = False
    supports_vaults = False
    supports_cascade = False

    def __init__(
        self,
        db_path: str | Path | None = None,
        embedder: Embedder | None = None,
        *,
        top_k: int = 5,
    ) -> None:
        self.db_path = db_path
        self.embedder = embedder or HashTestEmbedder(dim=256)
        self.top_k = top_k
        self._records: list[StoredRecord] = []
        self._matrix = np.zeros((0, self.embedder.dim), dtype=np.float32)
        self._record_positions: dict[str, int] = {}
        self._seed_ids: dict[int, str] = {}
        self._counter = 0

    def _next_id(self) -> str:
        self._counter += 1
        return f"flat-{self._counter:06d}"

    def _append(self, content: str, *, vault_id: str, seed_index: int | None = None, kind: str = "seed", **metadata: Any) -> StoredRecord:
        vector = self.embedder.embed([content])[0]
        norm = float(np.linalg.norm(vector))
        if norm > 0:
            vector = vector / norm
        record = StoredRecord(
            record_id=self._next_id(),
            content=content,
            vault_id=vault_id,
            seed_index=seed_index,
            kind=kind,
            metadata=metadata,
        )
        self._record_positions[record.record_id] = len(self._records)
        self._records.append(record)
        if self._matrix.shape[0] == 0:
            self._matrix = vector.reshape(1, -1).astype(np.float32)
        else:
            self._matrix = np.vstack([self._matrix, vector.reshape(1, -1).astype(np.float32)])
        return record

    def add(self, content: str, vault_id: str = "work", **metadata: Any) -> StoredRecord:
        return self._append(content, vault_id=vault_id, kind="direct", **metadata)

    def search(self, query: str, *, top_k: int | None = None) -> list[StoredRecord]:
        result = self.query(query, top_k=top_k)
        by_id = {record.record_id: record for record in self._records}
        return [by_id[mid] for mid in result.selected_ids if mid in by_id]

    def seed_case(self, case: BenchCase) -> dict[int, str]:
        self._seed_ids = {}
        for idx, memory in enumerate(case.seed_memories):
            text = f"{memory.content} {memory.context_scope}".strip()
            record = self._append(
                text,
                vault_id=memory.vault_id,
                seed_index=idx,
                privacy_level=memory.privacy_level,
                memory_type=memory.memory_type,
                is_pinned=memory.is_pinned,
                ttl_hours=memory.ttl_hours,
            )
            self._seed_ids[idx] = record.record_id
        return dict(self._seed_ids)

    def ingest_event(self, event: TurnEvent, *, default_vault: str | None = None, llm: Any | None = None) -> dict[str, Any]:
        content = event.user_text
        if event.assistant_text:
            content = f"{content}\n{event.assistant_text}"
        vault_id = event.vault_id or default_vault or "work"
        record = self._append(content, vault_id=vault_id, kind="turn")
        return {"status": "appended", "stored": 1, "record_id": record.record_id}

    def query(self, query: str, *, vault_id: str | None = None, mixed_secondary: str | None = None, top_k: int | None = None) -> ContextResult:
        started = time.perf_counter()
        active = self.active_records()
        if not active or self._matrix.shape[0] == 0:
            latency = round((time.perf_counter() - started) * 1000.0, 4)
            return ContextResult(context="", tokens_est=0, latency_ms=latency, selected_ids=[], report={"mode": "flat_rag"})
        query_vector = self.embedder.embed([query])[0]
        norm = float(np.linalg.norm(query_vector))
        if norm > 0:
            query_vector = query_vector / norm
        scores = self._matrix @ query_vector.astype(np.float32)
        k = min(top_k or self.top_k, len(self._records))
        top_indices = np.argsort(-scores)[:k]
        selected = [self._records[int(i)] for i in top_indices if int(i) < len(self._records)]
        context = _context_from_records(selected)
        latency = round((time.perf_counter() - started) * 1000.0, 4)
        return ContextResult(
            context=context,
            tokens_est=estimate_tokens(context),
            latency_ms=latency,
            selected_ids=[record.record_id for record in selected],
            excluded=[],
            report={"mode": "flat_rag", "top_k": k, "records": len(self._records), "privacy_gate": False, "vault_filter": False},
        )

    def forget(self, memory_id: str) -> bool:
        position = self._record_positions.pop(memory_id, None)
        if position is None or position >= len(self._records):
            return False
        if self._records[position].record_id != memory_id:
            return False
        self._records.pop(position)
        self._matrix = np.delete(self._matrix, position, axis=0) if self._matrix.shape[0] else self._matrix
        self._record_positions = {record.record_id: i for i, record in enumerate(self._records)}
        return True

    def active_records(self) -> list[StoredRecord]:
        return [record for record in self._records if record.active]

    def all_records(self) -> list[StoredRecord]:
        return list(self._records)

    def close(self) -> None:
        return None


class BaselineFullContext:
    """Baseline C: concatenate every memory and turn in chronological order."""

    name = "full_context"
    display_name = "Baseline C · Full Context"
    supports_ttl = False
    supports_vaults = False
    supports_cascade = False

    def __init__(self, db_path: str | Path | None = None, embedder: Embedder | None = None) -> None:
        self.db_path = db_path
        self.embedder = embedder
        self._records: list[StoredRecord] = []
        self._seed_ids: dict[int, str] = {}
        self._counter = 0

    def _append(self, content: str, vault_id: str, *, seed_index: int | None = None, kind: str = "seed", **metadata: Any) -> StoredRecord:
        self._counter += 1
        record = StoredRecord(
            record_id=f"full-{self._counter:06d}",
            content=content,
            vault_id=vault_id,
            seed_index=seed_index,
            kind=kind,
            metadata=metadata,
        )
        self._records.append(record)
        return record

    def add(self, content: str, vault_id: str = "work", **metadata: Any) -> StoredRecord:
        return self._append(content, vault_id, kind="direct", **metadata)

    def search(self, query: str, *, top_k: int | None = None) -> list[StoredRecord]:
        return self.active_records()

    def seed_case(self, case: BenchCase) -> dict[int, str]:
        self._seed_ids = {}
        for idx, memory in enumerate(case.seed_memories):
            record = self._append(
                memory.content,
                memory.vault_id,
                seed_index=idx,
                privacy_level=memory.privacy_level,
                memory_type=memory.memory_type,
                is_pinned=memory.is_pinned,
            )
            self._seed_ids[idx] = record.record_id
        return dict(self._seed_ids)

    def ingest_event(self, event: TurnEvent, *, default_vault: str | None = None, llm: Any | None = None) -> dict[str, Any]:
        content = event.user_text
        if event.assistant_text:
            content = f"{content}\n{event.assistant_text}"
        record = self._append(content, event.vault_id or default_vault or "work", kind="turn")
        return {"status": "appended", "stored": 1, "record_id": record.record_id}

    def query(self, query: str, *, vault_id: str | None = None, mixed_secondary: str | None = None, top_k: int = 5) -> ContextResult:
        started = time.perf_counter()
        records = self.active_records()
        context = _context_from_records(records)
        latency = round((time.perf_counter() - started) * 1000.0, 4)
        return ContextResult(
            context=context,
            tokens_est=estimate_tokens(context),
            latency_ms=latency,
            selected_ids=[record.record_id for record in records],
            excluded=[],
            report={"mode": "full_context", "records": len(records), "privacy_gate": False, "vault_filter": False},
        )

    def forget(self, memory_id: str) -> bool:
        for record in self._records:
            if record.record_id == memory_id and record.active:
                record.active = False
                return True
        return False

    def active_records(self) -> list[StoredRecord]:
        return [record for record in self._records if record.active]

    def all_records(self) -> list[StoredRecord]:
        return list(self._records)

    def close(self) -> None:
        return None


class MemLocketSystem:
    """MemLocket SDK path, with real routing, gates, ingest, and retrieval."""

    supports_ttl = True
    supports_vaults = True
    supports_cascade = True

    def __init__(
        self,
        db_path: str | Path,
        *,
        mode: Literal["fts", "hybrid"] = "hybrid",
        embedder: Embedder | None = None,
    ) -> None:
        self.mode = mode
        self.name = "memlocket_hybrid" if mode == "hybrid" else "memlocket_fts"
        self.display_name = "Baseline D · MemLocket Hybrid" if mode == "hybrid" else "Baseline D · MemLocket FTS5"
        self.embedder = (embedder or HashTestEmbedder(dim=256)) if mode == "hybrid" else None
        self.db_path = Path(db_path)
        self.sdk = MemLocket(self.db_path, embedder=self.embedder)
        self.seed_ids: dict[int, str] = {}
        self.entity_ids: dict[str, str] = {}
        self.ingest_results: list[Any] = []
        self.operations: list[dict[str, Any]] = []

    def create_vaults(self, case: BenchCase) -> None:
        vaults = {memory.vault_id for memory in case.seed_memories}
        vaults.add(case.expected.query_vault or (case.seed_memories[0].vault_id if case.seed_memories else "work"))
        if case.expected.mixed_secondary:
            vaults.add(case.expected.mixed_secondary)
        vaults.update(entity.vault_id for entity in case.seed_entities)
        for event in case.turns:
            vaults.add(event.vault_id or case.expected.query_vault or "work")
        for vault_id in sorted(vaults):
            if vault_id:
                self.sdk.create_vault(vault_id)

    def seed_case(self, case: BenchCase) -> dict[int, str]:
        self.create_vaults(case)
        self.entity_ids = {}
        for entity in case.seed_entities:
            record = self.sdk.register_entity(
                canonical_name=entity.canonical_name,
                vault_id=entity.vault_id,
                aliases=entity.aliases,
                entity_type=entity.entity_type,
            )
            self.entity_ids[entity.canonical_name] = record.entity_id

        self.seed_ids = {}
        for idx, memory in enumerate(case.seed_memories):
            entity_ids = [self.entity_ids[name] for name in memory.entity_names if name in self.entity_ids]
            item = self.sdk.add(
                content=memory.content,
                vault_id=memory.vault_id,
                memory_type=memory.memory_type,
                privacy_level=memory.privacy_level,
                context_scope=memory.context_scope,
                is_pinned=memory.is_pinned,
                ttl_hours=memory.ttl_hours,
                entity_ids=entity_ids,
            )
            self.seed_ids[idx] = item.memory_id

        for link in case.seed_links:
            source = self.seed_ids.get(link.source_index)
            target = self.seed_ids.get(link.target_index)
            if source and target:
                self.sdk.link(source, target, relation_type=link.relation_type, strength=link.strength)
        return dict(self.seed_ids)

    def ingest_event(self, event: TurnEvent, *, default_vault: str | None = None, llm: Any | None = None) -> Any:
        proposal = materialize_proposal(event.proposal, self.seed_ids)
        effective_llm = llm
        if effective_llm is None and proposal is not None:
            effective_llm = ScriptedConsolidatorLLM(proposal)
        result = self.sdk.ingest_turn(
            user_text=event.user_text,
            assistant_text=event.assistant_text,
            vault_id=event.vault_id or default_vault,
            session_id=event.session_id or "bench-session",
            llm=effective_llm,
        )
        self.ingest_results.append(result)
        self.operations.append(result.model_dump(mode="json"))
        return result

    def query(self, query: str, *, vault_id: str | None = None, mixed_secondary: str | None = None, top_k: int = 5) -> ContextResult:
        pack = self.sdk.pack(query, vault_id=vault_id, mixed_secondary=mixed_secondary)
        selected_items = [*pack.l0_items, *pack.l1_items, *pack.conflict_items]
        selected_ids: list[str] = []
        for item in selected_items:
            if item.memory_id not in selected_ids:
                selected_ids.append(item.memory_id)
        report = pack.report.model_dump(mode="json")
        return ContextResult(
            context=pack.rendered_context,
            tokens_est=int(report.get("tokens_used", {}).get("total", estimate_tokens(pack.rendered_context))),
            latency_ms=float(report.get("latency_ms", 0.0)),
            selected_ids=selected_ids,
            excluded=report.get("excluded", []),
            report=report,
        )

    def pack(self, query: str, *, vault_id: str | None = None, mixed_secondary: str | None = None) -> ContextResult:
        return self.query(query, vault_id=vault_id, mixed_secondary=mixed_secondary)

    def forget(self, memory_id: str) -> bool:
        return self.sdk.forget(memory_id)

    def all_items(self) -> list[MemoryItem]:
        return self.sdk.db.list_all_memories()

    def active_items(self) -> list[MemoryItem]:
        return [item for item in self.all_items() if item.status == MemoryStatus.ACTIVE and item.valid_to is None]

    def active_records(self) -> list[StoredRecord]:
        id_to_index = {mid: idx for idx, mid in self.seed_ids.items()}
        records: list[StoredRecord] = []
        for item in self.active_items():
            records.append(
                StoredRecord(
                    record_id=item.memory_id,
                    content=item.content,
                    vault_id=item.vault_id,
                    privacy_level=item.privacy_level.value,
                    memory_type=item.memory_type.value,
                    is_pinned=item.is_pinned,
                    ttl_expires_at=item.ttl_expires_at,
                    seed_index=id_to_index.get(item.memory_id),
                    kind="seed" if item.memory_id in id_to_index.values() else "turn",
                )
            )
        return records

    def all_records(self) -> list[StoredRecord]:
        id_to_index = {mid: idx for idx, mid in self.seed_ids.items()}
        records: list[StoredRecord] = []
        for item in self.all_items():
            records.append(
                StoredRecord(
                    record_id=item.memory_id,
                    content=item.content,
                    vault_id=item.vault_id,
                    privacy_level=item.privacy_level.value,
                    memory_type=item.memory_type.value,
                    is_pinned=item.is_pinned,
                    ttl_expires_at=item.ttl_expires_at,
                    seed_index=id_to_index.get(item.memory_id),
                    kind="seed" if item.memory_id in id_to_index.values() else "turn",
                    active=item.status == MemoryStatus.ACTIVE and item.valid_to is None,
                )
            )
        return records

    def get_rowid(self, memory_id: str) -> int | None:
        row = self.sdk.db._conn.execute(
            "SELECT rowid FROM memories WHERE memory_id = ?",
            (memory_id,),
        ).fetchone()
        return int(row[0]) if row is not None else None

    def hard_delete_residuals(
        self,
        memory_id: str,
        query_text: str = "",
        *,
        target_rowid: int | None = None,
        target_content: str = "",
    ) -> dict[str, int]:
        conn = self.sdk.db._conn
        counts = {
            "memories": int(conn.execute("SELECT COUNT(*) FROM memories WHERE memory_id = ?", (memory_id,)).fetchone()[0]),
            "memory_entities": int(conn.execute("SELECT COUNT(*) FROM memory_entities WHERE memory_id = ?", (memory_id,)).fetchone()[0]),
            "memory_links": int(conn.execute("SELECT COUNT(*) FROM memory_links WHERE source_id = ? OR target_id = ?", (memory_id, memory_id)).fetchone()[0]),
        }
        fts_hits: set[str] = set()
        for probe in (query_text, target_content):
            if probe:
                fts_hits.update(mid for mid, _score in self.sdk.db.fts_search(probe, limit=500))
        fts_search_residual = 1 if memory_id in fts_hits else 0
        fts_direct = 0
        if target_rowid is not None:
            fts_direct = int(
                conn.execute(
                    "SELECT COUNT(*) FROM memories_fts_docsize WHERE id = ?",
                    (target_rowid,),
                ).fetchone()[0]
            )
        counts["memories_fts"] = max(fts_search_residual, fts_direct)
        counts["memories_fts_direct"] = fts_direct
        counts["memories_fts_search"] = fts_search_residual
        vector_ids = set(getattr(self.sdk.vector_index, "_ids", [])) if self.sdk.vector_index is not None else set()
        counts["vector_index"] = 1 if memory_id in vector_ids else 0
        counts["residual_total"] = sum(
            counts[key]
            for key in ("memories", "memory_entities", "memory_links", "memories_fts", "vector_index")
        )
        return counts

    def close(self) -> None:
        self.sdk.close()


SYSTEM_NAMES = ["no_memory", "flat_rag", "full_context", "memlocket_fts", "memlocket_hybrid"]
SYSTEM_DISPLAY_NAMES = {
    "no_memory": "Baseline A · No Memory",
    "flat_rag": "Baseline B · Flat RAG",
    "full_context": "Baseline C · Full Context",
    "memlocket_fts": "Baseline D-1 · MemLocket FTS5",
    "memlocket_hybrid": "Baseline D-2 · MemLocket Hybrid",
}


def create_system(
    name: str,
    db_path: str | Path,
    *,
    embedder: Embedder | None = None,
) -> BaselineNoMemory | BaselineFlatRAG | BaselineFullContext | MemLocketSystem:
    shared_embedder = embedder or HashTestEmbedder(dim=256)
    if name == "no_memory":
        return BaselineNoMemory(db_path, shared_embedder)
    if name == "flat_rag":
        return BaselineFlatRAG(db_path, shared_embedder)
    if name == "full_context":
        return BaselineFullContext(db_path, shared_embedder)
    if name == "memlocket_fts":
        return MemLocketSystem(db_path, mode="fts", embedder=None)
    if name == "memlocket_hybrid":
        return MemLocketSystem(db_path, mode="hybrid", embedder=shared_embedder)
    raise ValueError(f"unknown benchmark system: {name}")


__all__ = [
    "BaselineFlatRAG",
    "BaselineFullContext",
    "BaselineNoMemory",
    "BenchmarkSystem",
    "ContextResult",
    "MemLocketSystem",
    "SYSTEM_DISPLAY_NAMES",
    "SYSTEM_NAMES",
    "ScriptedConsolidatorLLM",
    "StoredRecord",
    "create_system",
    "materialize_proposal",
]
