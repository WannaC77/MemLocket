"""SQLite WAL single-source-of-truth storage layer with FTS5 sync triggers."""

from __future__ import annotations

import functools
import json
import random
import re
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, TypeVar

from memlocket.core.models import (
    EntityRecord,
    HALF_LIFE_MENTION_EMA_DAYS,
    MAX_MENTION_EMA,
    MemoryItem,
    MemoryStatus,
    MemoryType,
    PrivacyLevel,
    compute_effective_mention_ema,
    generate_ulid,
    parse_iso_utc,
    utc_now_iso,
)
from memlocket.core.tokenizer import BilingualTokenizer

SCHEMA_VERSION = 3

_LOCKED_METHOD = TypeVar("_LOCKED_METHOD", bound=Callable[..., Any])


def _synchronize_memory_db(cls: type) -> type:
    """Serialize every MemoryDB operation on one reentrant instance lock."""
    for name, member in list(vars(cls).items()):
        if name in {"__init__", "_connect", "transaction"} or name.startswith("__"):
            continue
        if isinstance(member, (staticmethod, classmethod)) or not callable(member):
            continue

        @functools.wraps(member)
        def _locked(self: Any, *args: Any, __member: Callable[..., Any] = member, **kwargs: Any) -> Any:
            with self._lock:
                return __member(self, *args, **kwargs)

        setattr(cls, name, _locked)
    return cls


_DDL = """
CREATE TABLE IF NOT EXISTS meta (
    key             TEXT PRIMARY KEY,
    value           TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS vaults (
    vault_id        TEXT PRIMARY KEY,
    parent_vault    TEXT REFERENCES vaults(vault_id),
    description     TEXT DEFAULT '',
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memories (
    memory_id         TEXT PRIMARY KEY,
    vault_id          TEXT NOT NULL REFERENCES vaults(vault_id),
    memory_type       TEXT NOT NULL CHECK (memory_type IN ('semantic', 'episodic', 'procedural')),
    privacy_level     TEXT NOT NULL DEFAULT 'normal' CHECK (privacy_level IN ('public', 'normal', 'sensitive')),
    status            TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('staging', 'active', 'conflict_pending', 'archived', 'deprecated')),

    content           TEXT NOT NULL,
    context_scope     TEXT DEFAULT '',
    fts_tokens        TEXT NOT NULL,

    is_pinned         INTEGER NOT NULL DEFAULT 0 CHECK (is_pinned IN (0, 1)),
    confidence        REAL NOT NULL DEFAULT 0.85 CHECK (confidence >= 0.0 AND confidence <= 1.0),

    valid_from        TEXT NOT NULL,
    valid_to          TEXT,
    superseded_by     TEXT REFERENCES memories(memory_id) ON DELETE SET NULL,
    ttl_expires_at    TEXT,

    source_session    TEXT DEFAULT '',
    source_msg_id     TEXT DEFAULT '',
    raw_excerpt       TEXT DEFAULT '',
    write_reason      TEXT DEFAULT '',

    recall_count      INTEGER NOT NULL DEFAULT 0,
    last_recalled_at  TEXT,
    mention_count     INTEGER NOT NULL DEFAULT 0,
    mention_ema       REAL NOT NULL DEFAULT 0.0,
    last_mentioned_at TEXT,
    last_validated_at TEXT NOT NULL,
    created_at        TEXT NOT NULL,
    updated_at        TEXT NOT NULL,
    schema_version    INTEGER NOT NULL DEFAULT 3
);

CREATE INDEX IF NOT EXISTS idx_mem_gate ON memories(vault_id, status, privacy_level, valid_to);
CREATE INDEX IF NOT EXISTS idx_mem_ttl ON memories(ttl_expires_at) WHERE ttl_expires_at IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_mem_staging ON memories(status, created_at) WHERE status = 'staging';
CREATE INDEX IF NOT EXISTS idx_mem_status ON memories(status, updated_at);
CREATE INDEX IF NOT EXISTS idx_mem_vault_status ON memories(vault_id, status, updated_at);
CREATE INDEX IF NOT EXISTS idx_mem_staging_duplicate ON memories(vault_id, source_session, content) WHERE status = 'staging';

CREATE TABLE IF NOT EXISTS entities (
    entity_id       TEXT PRIMARY KEY,
    vault_id        TEXT NOT NULL REFERENCES vaults(vault_id),
    canonical_name  TEXT NOT NULL,
    aliases_json    TEXT NOT NULL DEFAULT '[]',
    entity_type     TEXT NOT NULL DEFAULT 'other',
    UNIQUE(vault_id, canonical_name)
);

CREATE TABLE IF NOT EXISTS memory_entities (
    memory_id       TEXT NOT NULL REFERENCES memories(memory_id) ON DELETE CASCADE,
    entity_id       TEXT NOT NULL REFERENCES entities(entity_id) ON DELETE CASCADE,
    PRIMARY KEY (memory_id, entity_id)
);
CREATE INDEX IF NOT EXISTS idx_me_entity ON memory_entities(entity_id);

CREATE TABLE IF NOT EXISTS memory_links (
    source_id       TEXT NOT NULL REFERENCES memories(memory_id) ON DELETE CASCADE,
    target_id       TEXT NOT NULL REFERENCES memories(memory_id) ON DELETE CASCADE,
    relation_type   TEXT NOT NULL,
    strength        REAL NOT NULL DEFAULT 0.7 CHECK (strength >= 0.0 AND strength <= 1.0),
    created_at      TEXT NOT NULL,
    PRIMARY KEY (source_id, target_id, relation_type)
);
CREATE INDEX IF NOT EXISTS idx_links_target ON memory_links(target_id);

CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    fts_tokens,
    content='memories',
    content_rowid='rowid',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS trg_memories_ai AFTER INSERT ON memories BEGIN
    INSERT INTO memories_fts(rowid, fts_tokens) VALUES (new.rowid, new.fts_tokens);
END;

CREATE TRIGGER IF NOT EXISTS trg_memories_ad AFTER DELETE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, fts_tokens) VALUES ('delete', old.rowid, old.fts_tokens);
END;

CREATE TRIGGER IF NOT EXISTS trg_memories_au AFTER UPDATE OF fts_tokens ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, fts_tokens) VALUES ('delete', old.rowid, old.fts_tokens);
    INSERT INTO memories_fts(rowid, fts_tokens) VALUES (new.rowid, new.fts_tokens);
END;

CREATE INDEX IF NOT EXISTS idx_mem_recall_gate ON memories(vault_id, status, valid_to, valid_from, ttl_expires_at);

    CREATE TABLE IF NOT EXISTS session_routes (
        session_id      TEXT PRIMARY KEY,
        primary_vault   TEXT NOT NULL,
        drift_vault     TEXT,
        drift_streak    INTEGER NOT NULL DEFAULT 0,
        updated_at      TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_session_routes_updated ON session_routes(updated_at);

    CREATE TABLE IF NOT EXISTS audit_logs (
    log_id          TEXT PRIMARY KEY,
    event_type      TEXT NOT NULL,
    vault_id        TEXT NOT NULL,
    query_text      TEXT DEFAULT '',
    report_json     TEXT NOT NULL,
    latency_ms      REAL,
    created_at      TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_audit_created ON audit_logs(created_at);
CREATE INDEX IF NOT EXISTS idx_audit_vault_created ON audit_logs(vault_id, created_at);

    CREATE TABLE IF NOT EXISTS ingest_dead_letters (
    dead_id         TEXT PRIMARY KEY,
    vault_id        TEXT NOT NULL,
    source_session  TEXT DEFAULT '',
    raw_payload     TEXT NOT NULL,
    error_msg       TEXT NOT NULL,
    created_at      TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_dead_letters_created ON ingest_dead_letters(created_at);
CREATE INDEX IF NOT EXISTS idx_dead_letters_vault ON ingest_dead_letters(vault_id, created_at);
"""


@_synchronize_memory_db
class MemoryDB:
    """SQLite WAL backing store for MemLocket."""

    def __init__(
        self,
        db_path: str | Path,
        tokenizer: BilingualTokenizer | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.RLock()
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.tokenizer = tokenizer or BilingualTokenizer()
        self._conn = self._connect()
        self._corpus_version = 0
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=10.0,
            isolation_level=None,  # explicit transactions via context manager
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        # SQLite temp BTrees are required by FTS5 merges. Keeping them in memory
        # makes the engine independent of host TEMP ACLs and avoids CANTOPEN
        # when a large merge would otherwise spill to disk.
        conn.execute("PRAGMA temp_store = MEMORY;")
        return conn

    def close(self) -> None:
        self._conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Run one exclusive write boundary, retrying transient SQLite lock contention."""
        with self._lock:
            if self._conn.in_transaction:
                yield self._conn
                return

            delay = 0.01
            for attempt in range(5):
                try:
                    self._conn.execute("BEGIN IMMEDIATE;")
                    break
                except sqlite3.OperationalError as exc:
                    message = str(exc).lower()
                    if ("locked" not in message and "busy" not in message) or attempt == 4:
                        raise
                    time.sleep(delay * random.uniform(1.0, 1.35))
                    delay = min(0.1, delay * 2.0)

            try:
                yield self._conn
                self._conn.execute("COMMIT;")
            except Exception:
                try:
                    self._conn.execute("ROLLBACK;")
                except sqlite3.OperationalError:
                    pass
                raise

    def _schema_state_is_current(self) -> bool:
        """Cheap read-only check used to avoid write locks on every CLI start."""
        try:
            rows = {
                str(row["key"]): str(row["value"])
                for row in self._conn.execute(
                    "SELECT key, value FROM meta WHERE key IN ('schema_version', 'tokenizer_mode')"
                ).fetchall()
            }
            if rows.get("schema_version") != str(SCHEMA_VERSION):
                return False
            if rows.get("tokenizer_mode") != self.tokenizer.mode:
                return False
            required_objects = {
                "memories",
                "memories_fts",
                "session_routes",
                "audit_logs",
                "ingest_dead_letters",
                "idx_mem_status",
                "idx_mem_vault_status",
                "idx_mem_staging_duplicate",
                "idx_mem_recall_gate",
                "idx_session_routes_updated",
                "idx_audit_created",
            }
            placeholders = ",".join("?" for _ in required_objects)
            found = {
                str(row["name"])
                for row in self._conn.execute(
                    f"SELECT name FROM sqlite_master WHERE name IN ({placeholders})",
                    tuple(sorted(required_objects)),
                ).fetchall()
            }
            if not required_objects.issubset(found):
                return False
            columns = {
                str(row["name"])
                for row in self._conn.execute("PRAGMA table_info(memories)").fetchall()
            }
        except sqlite3.OperationalError:
            return False
        return {
            "mention_count",
            "mention_ema",
            "last_mentioned_at",
        }.issubset(columns)

    def _init_schema(self) -> None:
        """Idempotently create v3 schema and migrate every older v2 database in place."""
        if self._schema_state_is_current():
            return

        memories_existed = self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'memories' LIMIT 1"
        ).fetchone() is not None
        self._conn.executescript(_DDL)
        existing_columns = {
            str(row["name"])
            for row in self._conn.execute("PRAGMA table_info(memories)").fetchall()
        }
        additions = (
            ("mention_count", "INTEGER NOT NULL DEFAULT 0"),
            ("mention_ema", "REAL NOT NULL DEFAULT 0.0"),
            ("last_mentioned_at", "TEXT"),
        )
        now = utc_now_iso()
        with self.transaction() as conn:
            for column, declaration in additions:
                if column not in existing_columns:
                    conn.execute(
                        f"ALTER TABLE memories ADD COLUMN {column} {declaration}"
                    )
            conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )
            conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('tokenizer_mode', ?)",
                (self.tokenizer.mode,),
            )
            for vid, desc in (
                ("shared", "Shared core identity, values, and universal constraints"),
                ("work", "Default work vault for professional rules and projects"),
                ("life", "Default life vault for personal preferences and events"),
            ):
                conn.execute(
                    "INSERT OR IGNORE INTO vaults(vault_id, parent_vault, description, created_at) VALUES (?, NULL, ?, ?)",
                    (vid, desc, now),
                )
            if memories_existed:
                # v2 rows become explicit v3 rows. Rebuilding the external-content
                # FTS index also makes a manually-constructed legacy database
                # immediately searchable instead of merely structurally migrated.
                conn.execute(
                    "UPDATE memories SET schema_version = ? WHERE schema_version != ?",
                    (SCHEMA_VERSION, SCHEMA_VERSION),
                )
                conn.execute("INSERT INTO memories_fts(memories_fts) VALUES('rebuild')")

    # ---- Vaults ----

    def ensure_vault(
        self,
        vault_id: str,
        parent_vault: str | None = None,
        description: str = "",
    ) -> None:
        """Create vault (and implied slash-separated parent vaults) if missing."""
        vault_id = vault_id.strip("/")
        if not vault_id:
            raise ValueError("vault_id cannot be empty")
        if parent_vault is None and "/" in vault_id:
            parent_vault = vault_id.rsplit("/", 1)[0]
        if parent_vault is not None:
            self.ensure_vault(parent_vault)
        if self._conn.execute(
            "SELECT 1 FROM vaults WHERE vault_id = ? LIMIT 1", (vault_id,)
        ).fetchone() is not None:
            return
        with self.transaction() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO vaults(vault_id, parent_vault, description, created_at) VALUES (?, ?, ?, ?)",
                (vault_id, parent_vault, description, utc_now_iso()),
            )

    def get_vault_ancestors(self, vault_id: str) -> list[str]:
        """Return parent vault chain (excluding vault_id itself), closest parent first."""
        ancestors: list[str] = []
        cur = vault_id
        visited = {cur}
        while True:
            row = self._conn.execute(
                "SELECT parent_vault FROM vaults WHERE vault_id = ?", (cur,)
            ).fetchone()
            if row is None or not row["parent_vault"]:
                break
            parent = row["parent_vault"]
            if parent in visited:
                break
            visited.add(parent)
            ancestors.append(parent)
            cur = parent
        return ancestors

    def list_vaults(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT vault_id, parent_vault, description, created_at FROM vaults ORDER BY vault_id"
        ).fetchall()
        return [dict(r) for r in rows]

    # ---- Entities ----

    def upsert_entity(
        self,
        vault_id: str,
        canonical_name: str,
        aliases: list[str] | None = None,
        entity_type: str = "other",
    ) -> EntityRecord:
        self.ensure_vault(vault_id)
        norm_name = canonical_name.strip()
        row = self._conn.execute(
            "SELECT * FROM entities WHERE vault_id = ? AND LOWER(canonical_name) = LOWER(?) ORDER BY rowid ASC LIMIT 1",
            (vault_id, norm_name),
        ).fetchone()
        alias_list = [a.strip() for a in (aliases or []) if a and a.strip()]
        if row is not None:
            existing_aliases = [str(a).strip() for a in json.loads(row["aliases_json"]) if str(a).strip()]
            seen_cf: set[str] = {str(row["canonical_name"]).strip().casefold()}
            merged: list[str] = []
            for a in [*existing_aliases, *alias_list]:
                cf = a.casefold()
                if cf not in seen_cf:
                    seen_cf.add(cf)
                    merged.append(a)
            merged.sort(key=lambda s: (s.casefold(), s))
            kept_name = str(row["canonical_name"])
            with self.transaction() as conn:
                conn.execute(
                    "UPDATE entities SET aliases_json = ?, entity_type = ? WHERE entity_id = ?",
                    (json.dumps(merged, ensure_ascii=False), entity_type or row["entity_type"], row["entity_id"]),
                )
            return EntityRecord(
                entity_id=row["entity_id"],
                vault_id=vault_id,
                canonical_name=kept_name,
                aliases=merged,
                entity_type=entity_type or row["entity_type"],
            )

        seen_cf_new: set[str] = {norm_name.casefold()}
        deduped_aliases: list[str] = []
        for a in alias_list:
            cf = a.casefold()
            if cf not in seen_cf_new:
                seen_cf_new.add(cf)
                deduped_aliases.append(a)
        deduped_aliases.sort(key=lambda s: (s.casefold(), s))
        rec = EntityRecord(
            vault_id=vault_id,
            canonical_name=norm_name,
            aliases=deduped_aliases,
            entity_type=entity_type,
        )
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO entities(entity_id, vault_id, canonical_name, aliases_json, entity_type) VALUES (?, ?, ?, ?, ?)",
                (
                    rec.entity_id,
                    rec.vault_id,
                    rec.canonical_name,
                    json.dumps(rec.aliases, ensure_ascii=False),
                    rec.entity_type,
                ),
            )
        return rec

    def deduplicate_entities(self) -> int:
        """Merge case-insensitive duplicate entities within the same vault."""
        rows = self._conn.execute(
            "SELECT rowid, entity_id, vault_id, canonical_name, aliases_json, entity_type FROM entities ORDER BY rowid ASC"
        ).fetchall()
        groups: dict[tuple[str, str], list[sqlite3.Row]] = {}
        for r in rows:
            key = (str(r["vault_id"]), str(r["canonical_name"]).strip().casefold())
            groups.setdefault(key, []).append(r)

        merged_count = 0
        with self.transaction() as conn:
            for group in groups.values():
                if len(group) <= 1:
                    continue
                survivor = group[0]
                survivor_id = str(survivor["entity_id"])
                seen_cf: set[str] = {str(survivor["canonical_name"]).strip().casefold()}
                merged_aliases: list[str] = []
                for item in group:
                    for raw_a in json.loads(item["aliases_json"] or "[]"):
                        a = str(raw_a).strip()
                        if a and a.casefold() not in seen_cf:
                            seen_cf.add(a.casefold())
                            merged_aliases.append(a)
                merged_aliases.sort(key=lambda s: (s.casefold(), s))
                conn.execute(
                    "UPDATE entities SET aliases_json = ? WHERE entity_id = ?",
                    (json.dumps(merged_aliases, ensure_ascii=False), survivor_id),
                )
                for dup in group[1:]:
                    dup_id = str(dup["entity_id"])
                    linked = conn.execute(
                        "SELECT memory_id FROM memory_entities WHERE entity_id = ?",
                        (dup_id,),
                    ).fetchall()
                    for lr in linked:
                        conn.execute(
                            "INSERT OR IGNORE INTO memory_entities(memory_id, entity_id) VALUES (?, ?)",
                            (str(lr["memory_id"]), survivor_id),
                        )
                    conn.execute("DELETE FROM memory_entities WHERE entity_id = ?", (dup_id,))
                    conn.execute("DELETE FROM entities WHERE entity_id = ?", (dup_id,))
                    merged_count += 1
        return merged_count

    def find_matching_entity_ids(self, query: str, vault_ids: list[str]) -> list[str]:
        """Match canonical names or aliases appearing as complete terms in query.

        ASCII aliases use alphanumeric word boundaries so a short alias such as
        ``go`` cannot match ``good morning``. CJK names retain substring matching
        because whitespace-delimited boundaries are not meaningful there.
        """
        if not query or not vault_ids:
            return []
        q_lower = query.casefold()
        placeholders = ",".join("?" for _ in vault_ids)
        rows = self._conn.execute(
            f"SELECT entity_id, canonical_name, aliases_json FROM entities WHERE vault_id IN ({placeholders})",
            vault_ids,
        ).fetchall()
        matched: list[str] = []
        for row in rows:
            names = [row["canonical_name"], *json.loads(row["aliases_json"])]
            for name in names:
                term = str(name).strip().casefold()
                if len(term) < 2:
                    continue
                if term.isascii():
                    pattern = rf"(?<![a-z0-9_]){re.escape(term)}(?![a-z0-9_])"
                    if re.search(pattern, q_lower):
                        matched.append(row["entity_id"])
                        break
                elif term in q_lower:
                    matched.append(row["entity_id"])
                    break
        return matched



    # ---- Memories CRUD ----

    def _row_to_item(self, row: sqlite3.Row, entities: list[str] | None = None) -> MemoryItem:
        return MemoryItem(
            memory_id=row["memory_id"],
            vault_id=row["vault_id"],
            memory_type=MemoryType(row["memory_type"]),
            privacy_level=PrivacyLevel(row["privacy_level"]),
            status=MemoryStatus(row["status"]),
            content=row["content"],
            context_scope=row["context_scope"],
            is_pinned=bool(row["is_pinned"]),
            confidence=float(row["confidence"]),
            valid_from=row["valid_from"],
            valid_to=row["valid_to"],
            superseded_by=row["superseded_by"],
            ttl_expires_at=row["ttl_expires_at"],
            source_session=row["source_session"],
            source_msg_id=row["source_msg_id"],
            raw_excerpt=row["raw_excerpt"],
            write_reason=row["write_reason"],
            recall_count=int(row["recall_count"]),
            last_recalled_at=row["last_recalled_at"],
            mention_count=int(row["mention_count"]),
            mention_ema=float(row["mention_ema"]),
            last_mentioned_at=row["last_mentioned_at"],
            last_validated_at=row["last_validated_at"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            schema_version=int(row["schema_version"]),
            entities=entities or [],
        )

    def _build_fts_payload_on(
        self,
        conn: sqlite3.Connection,
        content: str,
        context_scope: str,
        *,
        entity_ids: list[str] | None = None,
        memory_id: str | None = None,
    ) -> str:
        """Build FTS5 tokens from content, context_scope, and attached entity names/aliases."""
        parts: list[str] = []
        if content:
            parts.append(content)
        if context_scope:
            parts.append(context_scope)

        eids: list[str] = list(dict.fromkeys(entity_ids or []))
        if memory_id:
            linked = conn.execute(
                "SELECT entity_id FROM memory_entities WHERE memory_id = ?",
                (memory_id,),
            ).fetchall()
            for row in linked:
                eid = str(row["entity_id"])
                if eid not in eids:
                    eids.append(eid)

        if eids:
            placeholders = ",".join("?" for _ in eids)
            ent_rows = conn.execute(
                f"SELECT canonical_name, aliases_json FROM entities WHERE entity_id IN ({placeholders})",
                eids,
            ).fetchall()
            seen_terms: set[str] = set()
            for er in ent_rows:
                cname = str(er["canonical_name"] or "").strip()
                if cname and cname not in seen_terms:
                    seen_terms.add(cname)
                    parts.append(cname)
                try:
                    aliases = json.loads(er["aliases_json"] or "[]")
                except json.JSONDecodeError:
                    aliases = []
                for alias in aliases:
                    text = str(alias or "").strip()
                    if text and text not in seen_terms:
                        seen_terms.add(text)
                        parts.append(text)

        return self.tokenizer.to_fts_string(" ".join(parts).strip())

    def insert_memory(
        self,
        item: MemoryItem,
        entity_ids: list[str] | None = None,
    ) -> MemoryItem:
        self.ensure_vault(item.vault_id)
        with self.transaction() as conn:
            fts_payload = self._build_fts_payload_on(
                conn,
                item.content,
                item.context_scope,
                entity_ids=entity_ids,
            )
            conn.execute(
                """
                INSERT INTO memories(
                    memory_id, vault_id, memory_type, privacy_level, status,
                    content, context_scope, fts_tokens,
                    is_pinned, confidence,
                    valid_from, valid_to, superseded_by, ttl_expires_at,
                    source_session, source_msg_id, raw_excerpt, write_reason,
                    recall_count, last_recalled_at,
                    mention_count, mention_ema, last_mentioned_at,
                    last_validated_at,
                    created_at, updated_at, schema_version
                ) VALUES (
                    ?, ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?, ?
                )
                """,
                (
                    item.memory_id,
                    item.vault_id,
                    item.memory_type.value,
                    item.privacy_level.value,
                    item.status.value,
                    item.content,
                    item.context_scope,
                    fts_payload,
                    1 if item.is_pinned else 0,
                    item.confidence,
                    item.valid_from,
                    item.valid_to,
                    item.superseded_by,
                    item.ttl_expires_at,
                    item.source_session,
                    item.source_msg_id,
                    item.raw_excerpt,
                    item.write_reason,
                    item.recall_count,
                    item.last_recalled_at,
                    item.mention_count,
                    item.mention_ema,
                    item.last_mentioned_at,
                    item.last_validated_at,
                    item.created_at,
                    item.updated_at,
                    item.schema_version,
                ),
            )
            for eid in entity_ids or []:
                conn.execute(
                    "INSERT OR IGNORE INTO memory_entities(memory_id, entity_id) VALUES (?, ?)",
                    (item.memory_id, eid),
                )
            self._corpus_version += 1
        return item

    def overwrite_memory_import(self, item: MemoryItem) -> bool:
        """Overwrite every persisted field in place without cascading old links."""
        self.ensure_vault(item.vault_id)
        fts_payload = self.tokenizer.to_fts_string(
            f"{item.content} {item.context_scope}".strip()
        )
        with self.transaction() as conn:
            cursor = conn.execute(
                """
                UPDATE memories SET
                    vault_id = ?, memory_type = ?, privacy_level = ?, status = ?,
                    content = ?, context_scope = ?, fts_tokens = ?,
                    is_pinned = ?, confidence = ?,
                    valid_from = ?, valid_to = ?, superseded_by = NULL,
                    ttl_expires_at = ?,
                    source_session = ?, source_msg_id = ?, raw_excerpt = ?,
                    write_reason = ?, recall_count = ?, last_recalled_at = ?,
                    mention_count = ?, mention_ema = ?, last_mentioned_at = ?,
                    last_validated_at = ?, created_at = ?, updated_at = ?,
                    schema_version = ?
                WHERE memory_id = ?
                """,
                (
                    item.vault_id,
                    item.memory_type.value,
                    item.privacy_level.value,
                    item.status.value,
                    item.content,
                    item.context_scope,
                    fts_payload,
                    1 if item.is_pinned else 0,
                    item.confidence,
                    item.valid_from,
                    item.valid_to,
                    item.ttl_expires_at,
                    item.source_session,
                    item.source_msg_id,
                    item.raw_excerpt,
                    item.write_reason,
                    item.recall_count,
                    item.last_recalled_at,
                    item.mention_count,
                    item.mention_ema,
                    item.last_mentioned_at,
                    item.last_validated_at,
                    item.created_at,
                    item.updated_at,
                    item.schema_version,
                    item.memory_id,
                ),
            )
            if cursor.rowcount > 0:
                self._corpus_version += 1
            return cursor.rowcount > 0



    def get_memory(self, memory_id: str) -> MemoryItem | None:
        row = self._conn.execute(
            "SELECT * FROM memories WHERE memory_id = ?", (memory_id,)
        ).fetchone()
        if row is None:
            return None
        ent_rows = self._conn.execute(
            """
            SELECT e.canonical_name FROM entities e
            JOIN memory_entities me ON me.entity_id = e.entity_id
            WHERE me.memory_id = ?
            """,
            (memory_id,),
        ).fetchall()
        return self._row_to_item(row, [r["canonical_name"] for r in ent_rows])

    def get_memories_by_ids(self, memory_ids: list[str]) -> dict[str, MemoryItem]:
        if not memory_ids:
            return {}
        placeholders = ",".join("?" for _ in memory_ids)
        rows = self._conn.execute(
            f"SELECT * FROM memories WHERE memory_id IN ({placeholders})",
            memory_ids,
        ).fetchall()
        ent_rows = self._conn.execute(
            f"""
            SELECT me.memory_id, e.canonical_name FROM memory_entities me
            JOIN entities e ON e.entity_id = me.entity_id
            WHERE me.memory_id IN ({placeholders})
            """,
            memory_ids,
        ).fetchall()
        ent_map: dict[str, list[str]] = {}
        for er in ent_rows:
            ent_map.setdefault(er["memory_id"], []).append(er["canonical_name"])
        return {
            r["memory_id"]: self._row_to_item(r, ent_map.get(r["memory_id"], []))
            for r in rows
        }

    def hard_delete_memory(self, memory_id: str) -> bool:
        """Cascade hard-delete from memories, memory_entities, memory_links, and FTS5."""
        with self.transaction() as conn:
            cur = conn.execute("DELETE FROM memories WHERE memory_id = ?", (memory_id,))
            if cur.rowcount > 0:
                self._corpus_version += 1
            return cur.rowcount > 0

    def supersede_memory(self, old_id: str, new_item: MemoryItem, entity_ids: list[str] | None = None) -> MemoryItem:
        """Bi-temporally replace old_id with new_item in a single atomic transaction."""
        now = utc_now_iso()
        self.ensure_vault(new_item.vault_id)
        with self.transaction() as conn:
            fts_payload = self._build_fts_payload_on(
                conn,
                new_item.content,
                new_item.context_scope,
                entity_ids=entity_ids,
            )
            conn.execute(
                """
                INSERT INTO memories(
                    memory_id, vault_id, memory_type, privacy_level, status,
                    content, context_scope, fts_tokens,
                    is_pinned, confidence,
                    valid_from, valid_to, superseded_by, ttl_expires_at,
                    source_session, source_msg_id, raw_excerpt, write_reason,
                    recall_count, last_recalled_at,
                    mention_count, mention_ema, last_mentioned_at,
                    last_validated_at, created_at, updated_at, schema_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    new_item.memory_id,
                    new_item.vault_id,
                    new_item.memory_type.value,
                    new_item.privacy_level.value,
                    new_item.status.value,
                    new_item.content,
                    new_item.context_scope,
                    fts_payload,
                    1 if new_item.is_pinned else 0,
                    new_item.confidence,
                    new_item.valid_from,
                    new_item.valid_to,
                    new_item.superseded_by,
                    new_item.ttl_expires_at,
                    new_item.source_session,
                    new_item.source_msg_id,
                    new_item.raw_excerpt,
                    new_item.write_reason,
                    new_item.recall_count,
                    new_item.last_recalled_at,
                    new_item.mention_count,
                    new_item.mention_ema,
                    new_item.last_mentioned_at,
                    new_item.last_validated_at,
                    new_item.created_at,
                    new_item.updated_at,
                    new_item.schema_version,
                ),
            )
            for eid in entity_ids or []:
                conn.execute(
                    "INSERT OR IGNORE INTO memory_entities(memory_id, entity_id) VALUES (?, ?)",
                    (new_item.memory_id, eid),
                )
            conn.execute(
                """
                UPDATE memories
                SET valid_to = ?, superseded_by = ?, status = 'deprecated', updated_at = ?
                WHERE memory_id = ?
                """,
                (now, new_item.memory_id, now, old_id),
            )
            self._corpus_version += 1
        return new_item

    def add_link(
        self,
        source_id: str,
        target_id: str,
        relation_type: str = "related_to",
        strength: float = 0.8,
    ) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO memory_links(source_id, target_id, relation_type, strength, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (source_id, target_id, relation_type, strength, utc_now_iso()),
            )

    def get_1hop_neighbors(
        self,
        memory_ids: list[str],
        min_strength: float = 0.7,
        limit: int = 10,
    ) -> list[tuple[str, str, float]]:
        """Return (neighbor_id, relation_type, strength) for 1-hop links (bidirectional)."""
        if not memory_ids:
            return []
        placeholders = ",".join("?" for _ in memory_ids)
        rows = self._conn.execute(
            f"""
            SELECT target_id AS neighbor_id, relation_type, strength
            FROM memory_links
            WHERE source_id IN ({placeholders}) AND strength >= ?
            UNION
            SELECT source_id AS neighbor_id, relation_type, strength
            FROM memory_links
            WHERE target_id IN ({placeholders}) AND strength >= ?
            ORDER BY strength DESC
            LIMIT ?
            """,
            (*memory_ids, min_strength, *memory_ids, min_strength, limit),
        ).fetchall()
        seed_set = set(memory_ids)
        return [
            (r["neighbor_id"], r["relation_type"], float(r["strength"]))
            for r in rows
            if r["neighbor_id"] not in seed_set
        ]

    # ---- Recall Primitives ----

    def fts_search(
        self,
        query: str,
        limit: int = 30,
        vault_ids: list[str] | None = None,
        active_only: bool = False,
        now_iso: str | None = None,
    ) -> list[tuple[str, float]]:
        """Run FTS5 with all eligibility filters pushed down before LIMIT."""
        if limit <= 0:
            return []
        if vault_ids is not None and not vault_ids:
            return []
        fts_q = self.tokenizer.build_fts_query(query)
        if not fts_q:
            return []
        clauses = ["memories_fts MATCH ?"]
        params: list[Any] = [fts_q]
        if active_only:
            now_value = now_iso or utc_now_iso()
            clauses.extend(
                [
                    "m.status = 'active'",
                    "m.valid_to IS NULL",
                    "m.valid_from <= ?",
                    "(m.ttl_expires_at IS NULL OR m.ttl_expires_at > ?)",
                ]
            )
            params.extend([now_value, now_value])
        if vault_ids is not None:
            placeholders = ",".join("?" for _ in vault_ids)
            clauses.append(f"m.vault_id IN ({placeholders})")
            params.extend(vault_ids)
        params.append(int(limit))
        rows = self._conn.execute(
            f"""
            SELECT m.memory_id, bm25(memories_fts) AS rank_score
            FROM memories_fts
            JOIN memories m ON m.rowid = memories_fts.rowid
            WHERE {' AND '.join(clauses)}
            ORDER BY rank_score ASC
            LIMIT ?
            """,
            params,
        ).fetchall()
        return [(row["memory_id"], float(row["rank_score"])) for row in rows]

    def entity_search(
        self,
        entity_ids: list[str],
        limit: int = 20,
        vault_ids: list[str] | None = None,
        active_only: bool = False,
        now_iso: str | None = None,
    ) -> list[str]:
        if not entity_ids or limit <= 0:
            return []
        if vault_ids is not None and not vault_ids:
            return []
        placeholders = ",".join("?" for _ in entity_ids)
        clauses = [f"me.entity_id IN ({placeholders})"]
        params: list[Any] = list(entity_ids)
        if vault_ids is not None:
            vault_placeholders = ",".join("?" for _ in vault_ids)
            clauses.append(f"m.vault_id IN ({vault_placeholders})")
            params.extend(vault_ids)
        if active_only:
            now_value = now_iso or utc_now_iso()
            clauses.extend(
                [
                    "m.status = 'active'",
                    "m.valid_to IS NULL",
                    "m.valid_from <= ?",
                    "(m.ttl_expires_at IS NULL OR m.ttl_expires_at > ?)",
                ]
            )
            params.extend([now_value, now_value])
        params.append(int(limit))
        rows = self._conn.execute(
            f"""
            SELECT me.memory_id, COUNT(*) AS hit_cnt
            FROM memory_entities me
            JOIN memories m ON m.memory_id = me.memory_id
            WHERE {' AND '.join(clauses)}
            GROUP BY me.memory_id
            ORDER BY hit_cnt DESC
            LIMIT ?
            """,
            params,
        ).fetchall()
        return [row["memory_id"] for row in rows]

    def get_active_memory_ids(
        self,
        vault_ids: list[str],
        now_iso: str | None = None,
    ) -> set[str]:
        """Return only active, currently valid IDs for vector top-k masking."""
        if not vault_ids:
            return set()
        now_value = now_iso or utc_now_iso()
        placeholders = ",".join("?" for _ in vault_ids)
        rows = self._conn.execute(
            f"""
            SELECT memory_id FROM memories
            WHERE vault_id IN ({placeholders})
              AND status = 'active'
              AND valid_to IS NULL
              AND valid_from <= ?
              AND (ttl_expires_at IS NULL OR ttl_expires_at > ?)
            """,
            (*vault_ids, now_value, now_value),
        ).fetchall()
        return {str(row["memory_id"]) for row in rows}

    def list_recent_active_memories(
        self,
        vault_id: str,
        limit: int = 15,
        now_iso: str | None = None,
    ) -> list[str]:
        """Return most recently updated active memory IDs in one vault."""
        if limit <= 0:
            return []
        clean_vault = vault_id.strip("/")
        now_value = now_iso or utc_now_iso()
        rows = self._conn.execute(
            """
            SELECT memory_id FROM memories
            WHERE vault_id = ?
              AND status = 'active'
              AND valid_to IS NULL
              AND valid_from <= ?
              AND (ttl_expires_at IS NULL OR ttl_expires_at > ?)
            ORDER BY updated_at DESC, created_at DESC
            LIMIT ?
            """,
            (clean_vault, now_value, now_value, limit),
        ).fetchall()
        return [str(row["memory_id"]) for row in rows]

    def fetch_l0_pinned(
        self,
        vault_ids: list[str],
        allow_sensitive_vault: str | None,
        now_iso: str | None = None,
    ) -> list[MemoryItem]:
        if not vault_ids:
            return []
        now_value = now_iso or utc_now_iso()
        placeholders = ",".join("?" for _ in vault_ids)
        rows = self._conn.execute(
            f"""
            SELECT * FROM memories
            WHERE vault_id IN ({placeholders})
              AND is_pinned = 1
              AND status = 'active'
              AND valid_to IS NULL
              AND valid_from <= ?
            ORDER BY CASE WHEN vault_id = 'shared' THEN 0 ELSE 1 END, updated_at DESC
            """,
            (*vault_ids, now_value),
        ).fetchall()
        items: list[MemoryItem] = []
        for row in rows:
            if (
                row["privacy_level"] == PrivacyLevel.SENSITIVE.value
                and row["vault_id"] != allow_sensitive_vault
            ):
                continue
            items.append(self._row_to_item(row))
        return items



    def fetch_staging_hot_buffer(
        self,
        vault_id: str,
        cutoff_iso: str,
        allow_sensitive_vault: str | None = None,
        now_iso: str | None = None,
        audit_exclusions: list[tuple[str, MemoryItem]] | None = None,
    ) -> list[MemoryItem]:
        """Return safe recent staging rows, with an optional bounded audit sink.

        Sensitive staging rows are visible only in the exact non-mixed primary
        vault. Expired or future TTL rows are never returned. Rejections are
        appended to ``audit_exclusions`` so the retriever can keep the glass-box
        report complete without ever exposing the row in L0.
        """
        now_value = now_iso or utc_now_iso()
        rows = self._conn.execute(
            """
            SELECT * FROM memories
            WHERE vault_id = ?
              AND status = 'staging'
              AND created_at >= ?
              AND created_at <= ?
            ORDER BY created_at DESC
            LIMIT 50
            """,
            (vault_id, cutoff_iso, now_value),
        ).fetchall()
        safe: list[MemoryItem] = []
        for row in rows:
            item = self._row_to_item(row)
            if (
                item.privacy_level == PrivacyLevel.SENSITIVE
                and item.vault_id != allow_sensitive_vault
            ):
                if audit_exclusions is not None:
                    audit_exclusions.append(("BLOCKED_BY_PRIVACY_GATE", item))
                continue
            if item.ttl_expires_at and parse_iso_utc(item.ttl_expires_at) <= parse_iso_utc(now_value):
                if audit_exclusions is not None:
                    audit_exclusions.append(("EXPIRED_TTL", item))
                continue
            safe.append(item)
            if len(safe) >= 10:
                break
        return safe



    def fetch_conflicts_pending(self, vault_ids: list[str], allow_sensitive_vault: str | None) -> list[MemoryItem]:
        if not vault_ids:
            return []
        placeholders = ",".join("?" for _ in vault_ids)
        rows = self._conn.execute(
            f"""
            SELECT * FROM memories
            WHERE vault_id IN ({placeholders})
              AND status = 'conflict_pending'
            ORDER BY updated_at DESC
            LIMIT 5
            """,
            vault_ids,
        ).fetchall()
        out: list[MemoryItem] = []
        for r in rows:
            if r["privacy_level"] == PrivacyLevel.SENSITIVE.value and r["vault_id"] != allow_sensitive_vault:
                continue
            out.append(self._row_to_item(r))
        return out

    def _bump_recall_stats_on(
        self,
        conn: sqlite3.Connection,
        memory_ids: list[str],
        now_iso: str | None = None,
    ) -> None:
        if not memory_ids:
            return
        placeholders = ",".join("?" for _ in memory_ids)
        conn.execute(
            f"""
            UPDATE memories
            SET recall_count = recall_count + 1, last_recalled_at = ?
            WHERE memory_id IN ({placeholders})
            """,
            (now_iso or utc_now_iso(), *memory_ids),
        )

    def bump_recall_stats(self, memory_ids: list[str]) -> None:
        if not memory_ids:
            return
        with self.transaction() as conn:
            self._bump_recall_stats_on(conn, memory_ids)

    # ---- WP7 real-mention evolution, session stickiness, and table services ----

    def record_memory_mention(
        self,
        memory_ids: list[str],
        weight: float = 1.0,
        now_iso: str | None = None,
    ) -> int:
        """Record genuine conversational confirmation, never retrieval exposure."""
        ids = list(dict.fromkeys(str(mid) for mid in memory_ids if str(mid or "").strip()))
        if not ids:
            return 0
        now_value = now_iso or utc_now_iso()
        now_dt = parse_iso_utc(now_value)
        delta = max(0.0, float(weight))
        placeholders = ",".join("?" for _ in ids)
        changed = 0
        with self.transaction() as conn:
            rows = conn.execute(
                f"""
                SELECT memory_id, mention_ema, last_mentioned_at
                FROM memories
                WHERE memory_id IN ({placeholders})
                  AND status = 'active'
                  AND valid_to IS NULL
                """,
                ids,
            ).fetchall()
            for row in rows:
                effective = compute_effective_mention_ema(
                    float(row["mention_ema"]),
                    row["last_mentioned_at"],
                    now_dt,
                )
                new_ema = min(MAX_MENTION_EMA, effective + delta)
                conn.execute(
                    """
                    UPDATE memories
                    SET mention_count = mention_count + 1,
                        mention_ema = ?,
                        last_mentioned_at = ?
                    WHERE memory_id = ?
                    """,
                    (new_ema, now_value, row["memory_id"]),
                )
                changed += 1
        return changed

    def reinforce_cooccurrence_links(
        self,
        memory_ids: list[str],
        *,
        relation_type: str = "co_occurs",
        initial_strength: float = 0.55,
        step: float = 0.12,
        max_strength: float = 0.95,
    ) -> int:
        """Grow canonical same-vault, same-privacy co-occurrence edges.

        Only the first four active IDs participate, so one turn can create at
        most six pairs. Cross-vault and sensitive/non-sensitive pairs are
        rejected again inside the write transaction, never only at the caller.
        """
        unique = sorted({str(mid) for mid in memory_ids if str(mid or "").strip()})
        if len(unique) < 2:
            return 0
        relation = (relation_type or "co_occurs").strip() or "co_occurs"
        floor_strength = max(0.0, min(1.0, float(initial_strength)))
        increment = max(0.0, min(1.0, float(step)))
        ceiling = max(floor_strength, min(1.0, float(max_strength)))
        placeholders = ",".join("?" for _ in unique)
        touched = 0
        with self.transaction() as conn:
            rows = conn.execute(
                f"""
                SELECT memory_id, vault_id, privacy_level
                FROM memories
                WHERE memory_id IN ({placeholders})
                  AND status = 'active'
                  AND valid_to IS NULL
                """,
                unique,
            ).fetchall()
            alive = {str(row["memory_id"]): row for row in rows}
            selected = [mid for mid in unique if mid in alive][:4]
            for index, left_id in enumerate(selected):
                left = alive[left_id]
                for right_id in selected[index + 1 :]:
                    right = alive[right_id]
                    if left["vault_id"] != right["vault_id"]:
                        continue
                    if left["privacy_level"] != right["privacy_level"]:
                        continue
                    a, b = sorted((left_id, right_id))
                    existing = conn.execute(
                        """
                        SELECT source_id, target_id, strength
                        FROM memory_links
                        WHERE relation_type = ?
                          AND ((source_id = ? AND target_id = ?)
                               OR (source_id = ? AND target_id = ?))
                        LIMIT 1
                        """,
                        (relation, a, b, b, a),
                    ).fetchone()
                    if existing is not None:
                        next_strength = min(
                            ceiling, float(existing["strength"]) + increment
                        )
                        conn.execute(
                            """
                            UPDATE memory_links
                            SET strength = ?
                            WHERE source_id = ? AND target_id = ?
                              AND relation_type = ?
                            """,
                            (
                                next_strength,
                                existing["source_id"],
                                existing["target_id"],
                                relation,
                            ),
                        )
                    else:
                        conn.execute(
                            """
                            INSERT INTO memory_links(
                                source_id, target_id, relation_type, strength, created_at
                            ) VALUES (?, ?, ?, ?, ?)
                            """,
                            (a, b, relation, floor_strength, utc_now_iso()),
                        )
                    touched += 1
        return touched

    def set_memory_pinned(self, memory_id: str, is_pinned: bool) -> bool:
        """Apply an explicit pin decision in place and refresh updated_at."""
        with self.transaction() as conn:
            cursor = conn.execute(
                "UPDATE memories SET is_pinned = ?, updated_at = ? WHERE memory_id = ?",
                (1 if is_pinned else 0, utc_now_iso(), memory_id),
            )
            return cursor.rowcount > 0

    def get_session_route(self, session_id: str) -> dict[str, Any] | None:
        if not session_id:
            return None
        row = self._conn.execute(
            "SELECT session_id, primary_vault, drift_vault, drift_streak, updated_at "
            "FROM session_routes WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        return dict(row) if row is not None else None

    def upsert_session_route(
        self,
        session_id: str,
        primary_vault: str,
        drift_vault: str | None,
        drift_streak: int,
    ) -> None:
        session = (session_id or "").strip()
        primary = (primary_vault or "").strip().strip("/")
        if not session or not primary:
            return
        primary = primary.strip("/")
        drift = (drift_vault or "").strip().strip("/") or None
        streak = max(0, int(drift_streak))
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO session_routes(
                    session_id, primary_vault, drift_vault, drift_streak, updated_at
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    primary_vault = excluded.primary_vault,
                    drift_vault = excluded.drift_vault,
                    drift_streak = excluded.drift_streak,
                    updated_at = excluded.updated_at
                """,
                (session, primary, drift, streak, utc_now_iso()),
            )

    def prune_session_routes(self, max_rows: int = 4096) -> int:
        cap = max(0, int(max_rows))
        with self.transaction() as conn:
            if cap == 0:
                cursor = conn.execute("DELETE FROM session_routes")
            else:
                cursor = conn.execute(
                    """
                    DELETE FROM session_routes
                    WHERE session_id IN (
                        SELECT session_id FROM session_routes
                        ORDER BY updated_at DESC, session_id DESC
                        LIMIT -1 OFFSET ?
                    )
                    """,
                    (cap,),
                )
            return max(0, cursor.rowcount)

    def corpus_cache_token(self) -> tuple[int, int]:
        """Return process-write and cross-process SQLite revision keys."""
        row = self._conn.execute("PRAGMA data_version").fetchone()
        data_version = int(row[0]) if row is not None else 0
        return int(self._corpus_version), data_version

    def iter_non_sensitive_active_domain_tokens(self, now_iso: str | None = None) -> list[tuple[str, str]]:
        """Read only currently-valid non-sensitive work/life FTS tokens."""
        now_value = now_iso or utc_now_iso()
        rows = self._conn.execute(
            """
            SELECT vault_id, fts_tokens
            FROM memories
            WHERE status = 'active'
              AND valid_to IS NULL
              AND valid_from <= ?
              AND (ttl_expires_at IS NULL OR ttl_expires_at > ?)
              AND privacy_level != 'sensitive'
              AND (
                    vault_id = 'work' OR vault_id LIKE 'work/%'
                 OR vault_id = 'life' OR vault_id LIKE 'life/%'
              )
            ORDER BY vault_id, memory_id
            """,
            (now_value, now_value),
        ).fetchall()
        return [(str(row["vault_id"]), str(row["fts_tokens"])) for row in rows]

    def list_pin_candidates(
        self,
        vault_ids: list[str] | None = None,
        *,
        min_mentions: int = 3,
        min_confidence: float = 0.80,
        include_sensitive: bool = False,
        limit: int = 200,
        now_iso: str | None = None,
    ) -> list[MemoryItem]:
        if vault_ids is not None and not vault_ids:
            return []
        now_value = now_iso or utc_now_iso()
        clauses = [
            "status = 'active'",
            "is_pinned = 0",
            "valid_to IS NULL",
            "valid_from <= ?",
            "(ttl_expires_at IS NULL OR ttl_expires_at > ?)",
            "ttl_expires_at IS NULL",
            "memory_type IN ('semantic', 'procedural')",
            "mention_count >= ?",
            "confidence >= ?",
        ]
        params: list[Any] = [
            now_value,
            now_value,
            max(0, int(min_mentions)),
            max(0.0, min(1.0, float(min_confidence))),
        ]
        if vault_ids is not None:
            placeholders = ",".join("?" for _ in vault_ids)
            clauses.append(f"vault_id IN ({placeholders})")
            params.extend(vault_ids)
        if not include_sensitive:
            clauses.append("privacy_level != 'sensitive'")
        params.append(max(1, min(int(limit), 1000)))
        rows = self._conn.execute(
            f"""
            SELECT * FROM memories
            WHERE {' AND '.join(clauses)}
            ORDER BY mention_count DESC, confidence DESC, updated_at DESC, memory_id
            LIMIT ?
            """,
            params,
        ).fetchall()
        return [self._row_to_item(row) for row in rows]

    def list_low_utility_candidates(
        self,
        *,
        vault_id: str | None = None,
        min_recall: int = 5,
        include_sensitive: bool = False,
        limit: int = 50,
        now_iso: str | None = None,
    ) -> list[MemoryItem]:
        now_value = now_iso or utc_now_iso()
        clauses = [
            "status = 'active'",
            "is_pinned = 0",
            "valid_to IS NULL",
            "valid_from <= ?",
            "(ttl_expires_at IS NULL OR ttl_expires_at > ?)",
            "recall_count >= ?",
            "mention_count = 0",
        ]
        params: list[Any] = [now_value, now_value, max(0, int(min_recall))]
        if vault_id is not None:
            clauses.append("vault_id = ?")
            params.append(vault_id)
        if not include_sensitive:
            clauses.append("privacy_level != 'sensitive'")
        params.append(max(1, min(int(limit), 1000)))
        rows = self._conn.execute(
            f"""
            SELECT * FROM memories
            WHERE {' AND '.join(clauses)}
            ORDER BY recall_count DESC, updated_at DESC
            LIMIT ?
            """,
            params,
        ).fetchall()
        return [self._row_to_item(row) for row in rows]

    def list_reflection_episodic_candidates(
        self,
        *,
        days: int = 14,
        vault_id: str | None = None,
        include_sensitive: bool = False,
        now_iso: str | None = None,
    ) -> list[MemoryItem]:
        now_value = now_iso or utc_now_iso()
        cutoff = (
            parse_iso_utc(now_value) - timedelta(days=max(0, int(days)))
        ).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        clauses = [
            "status = 'active'",
            "valid_to IS NULL",
            "memory_type = 'episodic'",
            "valid_from <= ?",
            "(ttl_expires_at IS NULL OR ttl_expires_at > ?)",
            "updated_at >= ?",
        ]
        params: list[Any] = [now_value, now_value, cutoff]
        if vault_id is not None:
            clauses.append("vault_id = ?")
            params.append(vault_id)
        if not include_sensitive:
            clauses.append("privacy_level != 'sensitive'")
        rows = self._conn.execute(
            f"""
            SELECT * FROM memories
            WHERE {' AND '.join(clauses)}
            ORDER BY updated_at DESC, memory_id
            """,
            params,
        ).fetchall()
        return [self._row_to_item(row) for row in rows]

    def list_strong_cooccurrence_edges(
        self,
        memory_ids: list[str],
        *,
        min_strength: float = 0.65,
    ) -> list[tuple[str, str, float]]:
        if len(memory_ids) < 2:
            return []
        ids = list(dict.fromkeys(memory_ids))
        placeholders = ",".join("?" for _ in ids)
        rows = self._conn.execute(
            f"""
            SELECT source_id, target_id, strength
            FROM memory_links
            WHERE relation_type = 'co_occurs'
              AND strength >= ?
              AND source_id IN ({placeholders})
              AND target_id IN ({placeholders})
            ORDER BY strength DESC, source_id, target_id
            """,
            (float(min_strength), *ids, *ids),
        ).fetchall()
        return [
            (str(row["source_id"]), str(row["target_id"]), float(row["strength"]))
            for row in rows
        ]

    def list_shared_entity_pairs(
        self,
        memory_ids: list[str],
    ) -> list[tuple[str, str, str]]:
        if len(memory_ids) < 2:
            return []
        ids = list(dict.fromkeys(memory_ids))
        placeholders = ",".join("?" for _ in ids)
        rows = self._conn.execute(
            f"""
            SELECT a.memory_id AS left_id, b.memory_id AS right_id,
                   a.entity_id AS entity_id
            FROM memory_entities a
            JOIN memory_entities b
              ON b.entity_id = a.entity_id
             AND a.memory_id < b.memory_id
            WHERE a.memory_id IN ({placeholders})
              AND b.memory_id IN ({placeholders})
            ORDER BY left_id, right_id, entity_id
            """,
            (*ids, *ids),
        ).fetchall()
        return [
            (str(row["left_id"]), str(row["right_id"]), str(row["entity_id"]))
            for row in rows
        ]

    def _write_audit_log_on(
        self,
        conn: sqlite3.Connection,
        *,
        event_type: str,
        vault_id: str,
        report_dict: dict[str, Any],
        query_text: str = "",
        latency_ms: float | None = None,
    ) -> str:
        log_id = generate_ulid()
        conn.execute(
            """
            INSERT INTO audit_logs(log_id, event_type, vault_id, query_text, report_json, latency_ms, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                log_id,
                event_type,
                vault_id,
                query_text,
                json.dumps(report_dict, ensure_ascii=False),
                latency_ms,
                utc_now_iso(),
            ),
        )
        return log_id

    def write_audit_log(
        self,
        event_type: str,
        vault_id: str,
        report_dict: dict[str, Any],
        query_text: str = "",
        latency_ms: float | None = None,
    ) -> str:
        with self.transaction() as conn:
            return self._write_audit_log_on(
                conn,
                event_type=event_type,
                vault_id=vault_id,
                report_dict=report_dict,
                query_text=query_text,
                latency_ms=latency_ms,
            )

    def persist_pack_audit(
        self,
        *,
        recalled_memory_ids: list[str],
        event_type: str,
        vault_id: str,
        report_dict: dict[str, Any],
        query_text: str = "",
        latency_ms: float | None = None,
    ) -> str:
        """Update recall counters and append the pack audit row in one write txn."""
        with self.transaction() as conn:
            self._bump_recall_stats_on(conn, recalled_memory_ids)
            return self._write_audit_log_on(
                conn,
                event_type=event_type,
                vault_id=vault_id,
                report_dict=report_dict,
                query_text=query_text,
                latency_ms=latency_ms,
            )

    def prune_audit_logs(self, keep_days: int = 30, max_rows: int = 10000) -> int:
        """Bound the audit ledger by age and by newest-N row retention."""
        days = max(0, int(keep_days))
        rows_cap = max(0, int(max_rows))
        cutoff = (
            datetime.now(timezone.utc) - timedelta(days=days)
        ).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        deleted = 0
        with self.transaction() as conn:
            cur = conn.execute("DELETE FROM audit_logs WHERE created_at < ?", (cutoff,))
            deleted += max(0, cur.rowcount)
            if rows_cap == 0:
                cur = conn.execute("DELETE FROM audit_logs")
            else:
                cur = conn.execute(
                    "DELETE FROM audit_logs WHERE log_id IN ("
                    "SELECT log_id FROM audit_logs ORDER BY created_at DESC LIMIT -1 OFFSET ?"
                    ")",
                    (rows_cap,),
                )
            deleted += max(0, cur.rowcount)
        return deleted

    def rebuild_fts(self) -> int:
        """Re-tokenize all memories (including attached entity names/aliases) and rebuild FTS5."""
        rows = self._conn.execute("SELECT memory_id, content, context_scope FROM memories").fetchall()
        with self.transaction() as conn:
            for row in rows:
                tokens = self._build_fts_payload_on(
                    conn,
                    str(row["content"] or ""),
                    str(row["context_scope"] or ""),
                    memory_id=str(row["memory_id"]),
                )
                conn.execute(
                    "UPDATE memories SET fts_tokens = ? WHERE memory_id = ?",
                    (tokens, row["memory_id"]),
                )
        self._corpus_version += 1
        return len(rows)



    def insert_dead_letter(
        self,
        vault_id: str,
        source_session: str,
        raw_payload: str | dict[str, Any],
        error_msg: str,
        dead_id: str | None = None,
    ) -> str:
        """Persist an unconsolidated turn so parsing failures never lose caller data."""
        did = dead_id or generate_ulid()
        payload = (
            json.dumps(raw_payload, ensure_ascii=False)
            if not isinstance(raw_payload, str)
            else raw_payload
        )
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO ingest_dead_letters(
                    dead_id, vault_id, source_session, raw_payload, error_msg, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (did, vault_id, source_session or "", payload, error_msg, utc_now_iso()),
            )
        return did

    def list_dead_letters(
        self,
        vault_id: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 1000))
        if vault_id is None:
            rows = self._conn.execute(
                "SELECT dead_id, vault_id, source_session, raw_payload, error_msg, created_at "
                "FROM ingest_dead_letters ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT dead_id, vault_id, source_session, raw_payload, error_msg, created_at "
                "FROM ingest_dead_letters WHERE vault_id = ? "
                "ORDER BY created_at DESC LIMIT ?",
                (vault_id, limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def list_audit_logs(
        self,
        event_type: str | None = None,
        vault_id: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 1000))
        clauses: list[str] = []
        params: list[Any] = []
        if event_type is not None:
            clauses.append("event_type = ?")
            params.append(event_type)
        if vault_id is not None:
            clauses.append("vault_id = ?")
            params.append(vault_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            f"SELECT log_id, event_type, vault_id, query_text, report_json, latency_ms, created_at "
            f"FROM audit_logs {where} ORDER BY created_at DESC LIMIT ?",
            (*params, limit),
        ).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            record = dict(row)
            try:
                record["report"] = json.loads(record.get("report_json") or "{}")
            except (TypeError, json.JSONDecodeError):
                record["report"] = {}
            out.append(record)
        return out

    def update_memory_in_place(
        self,
        memory_id: str,
        *,
        content: str | None = None,
        context_scope: str | None = None,
        raw_excerpt: str | None = None,
        source_msg_id: str | None = None,
        source_session: str | None = None,
        confidence: float | None = None,
        last_validated_at: str | None = None,
        updated_at: str | None = None,
        entity_ids: list[str] | None = None,
    ) -> MemoryItem | None:
        """Mutate a memory in place while keeping its FTS shadow column synchronized.

        This primitive intentionally never changes status/privacy/type: those are
        governance decisions and must be made explicitly by the calling layer.
        """
        existing = self.get_memory(memory_id)
        if existing is None:
            return None

        now = updated_at or utc_now_iso()
        new_content = existing.content if content is None else content
        new_scope = existing.context_scope if context_scope is None else context_scope
        updates: list[str] = []
        params: list[Any] = []

        if content is not None or context_scope is not None:
            updates.extend(["content = ?", "context_scope = ?", "fts_tokens = ?"])
            params.extend(
                [
                    new_content,
                    new_scope,
                    self.tokenizer.to_fts_string(f"{new_content} {new_scope}".strip()),
                ]
            )
        if raw_excerpt is not None:
            updates.append("raw_excerpt = ?")
            params.append(raw_excerpt)
        if source_msg_id is not None:
            updates.append("source_msg_id = ?")
            params.append(source_msg_id)
        if source_session is not None:
            updates.append("source_session = ?")
            params.append(source_session)
        if confidence is not None:
            updates.append("confidence = ?")
            params.append(confidence)
        if last_validated_at is not None:
            updates.append("last_validated_at = ?")
            params.append(last_validated_at)
        updates.append("updated_at = ?")
        params.append(now)

        with self.transaction() as conn:
            conn.execute(
                f"UPDATE memories SET {', '.join(updates)} WHERE memory_id = ?",
                (*params, memory_id),
            )
            for entity_id in entity_ids or []:
                conn.execute(
                    "INSERT OR IGNORE INTO memory_entities(memory_id, entity_id) VALUES (?, ?)",
                    (memory_id, entity_id),
                )
            if content is not None or context_scope is not None or entity_ids:
                refreshed_fts = self._build_fts_payload_on(
                    conn,
                    new_content,
                    new_scope,
                    memory_id=memory_id,
                )
                conn.execute(
                    "UPDATE memories SET fts_tokens = ? WHERE memory_id = ?",
                    (refreshed_fts, memory_id),
                )
            row = conn.execute(
                "SELECT * FROM memories WHERE memory_id = ?", (memory_id,)
            ).fetchone()
            if row is None:
                return None
            ent_rows = conn.execute(
                """
                SELECT e.canonical_name FROM entities e
                JOIN memory_entities me ON me.entity_id = e.entity_id
                WHERE me.memory_id = ? ORDER BY e.canonical_name
                """,
                (memory_id,),
            ).fetchall()
            self._corpus_version += 1
            return self._row_to_item(row, [r["canonical_name"] for r in ent_rows])

    def attach_entities(self, memory_id: str, entity_ids: list[str]) -> int:
        """Append entity associations and keep FTS5 entity/alias tokens synchronized."""
        if not entity_ids:
            return 0
        changed = 0
        with self.transaction() as conn:
            for entity_id in entity_ids:
                cur = conn.execute(
                    "INSERT OR IGNORE INTO memory_entities(memory_id, entity_id) VALUES (?, ?)",
                    (memory_id, entity_id),
                )
                changed += max(0, cur.rowcount)
            if changed > 0:
                row = conn.execute(
                    "SELECT content, context_scope FROM memories WHERE memory_id = ?",
                    (memory_id,),
                ).fetchone()
                if row is not None:
                    refreshed_fts = self._build_fts_payload_on(
                        conn,
                        str(row["content"] or ""),
                        str(row["context_scope"] or ""),
                        memory_id=memory_id,
                    )
                    conn.execute(
                        "UPDATE memories SET fts_tokens = ? WHERE memory_id = ?",
                        (refreshed_fts, memory_id),
                    )
                    self._corpus_version += 1
        return changed

    def delete_staging_by_session(self, vault_id: str, source_session: str) -> int:
        if not source_session:
            return 0
        with self.transaction() as conn:
            cur = conn.execute(
                "DELETE FROM memories WHERE vault_id = ? AND status = 'staging' "
                "AND source_session = ?",
                (vault_id, source_session),
            )
            return max(0, cur.rowcount)

    def has_staging_duplicate(
        self,
        vault_id: str,
        source_session: str,
        content: str,
    ) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM memories WHERE status = 'staging' AND vault_id = ? "
            "AND source_session = ? AND content = ? LIMIT 1",
            (vault_id, source_session, content),
        ).fetchone()
        return row is not None



    def cleanup_expired_staging(self, older_than_minutes: int = 30) -> int:
        minutes = max(0, int(older_than_minutes))
        cutoff = (
            datetime.now(timezone.utc) - timedelta(minutes=minutes)
        ).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        with self.transaction() as conn:
            cur = conn.execute(
                "DELETE FROM memories WHERE status = 'staging' AND created_at < ?",
                (cutoff,),
            )
            return max(0, cur.rowcount)

    def list_entities_in_vault(
        self,
        vault_id: str,
        limit: int = 100,
    ) -> list[EntityRecord]:
        limit = max(1, min(int(limit), 1000))
        rows = self._conn.execute(
            "SELECT entity_id, vault_id, canonical_name, aliases_json, entity_type "
            "FROM entities WHERE vault_id = ? ORDER BY canonical_name LIMIT ?",
            (vault_id, limit),
        ).fetchall()
        return [self._entity_row_to_record(row) for row in rows]

    def list_all_entities(self) -> list[EntityRecord]:
        rows = self._conn.execute(
            "SELECT entity_id, vault_id, canonical_name, aliases_json, entity_type "
            "FROM entities ORDER BY vault_id, canonical_name"
        ).fetchall()
        return [self._entity_row_to_record(row) for row in rows]

    @staticmethod
    def _entity_row_to_record(row: sqlite3.Row) -> EntityRecord:
        try:
            aliases = json.loads(row["aliases_json"] or "[]")
        except (TypeError, json.JSONDecodeError):
            aliases = []
        return EntityRecord(
            entity_id=row["entity_id"],
            vault_id=row["vault_id"],
            canonical_name=row["canonical_name"],
            aliases=[str(a) for a in aliases],
            entity_type=row["entity_type"],
        )

    def get_entity(self, entity_id: str) -> EntityRecord | None:
        row = self._conn.execute(
            "SELECT entity_id, vault_id, canonical_name, aliases_json, entity_type "
            "FROM entities WHERE entity_id = ?",
            (entity_id,),
        ).fetchone()
        return self._entity_row_to_record(row) if row is not None else None

    def import_entity_record(self, record: EntityRecord, overwrite: bool = False) -> bool:
        """Import an entity while preserving its exported public ID.

        Returns True only when a new row was inserted. Canonical-name uniqueness
        collisions are deliberately rejected and should be resolved by the caller.
        """
        self.ensure_vault(record.vault_id)
        aliases_json = json.dumps(sorted(set(record.aliases)), ensure_ascii=False)
        row = self._conn.execute(
            "SELECT entity_id FROM entities WHERE entity_id = ?", (record.entity_id,)
        ).fetchone()
        with self.transaction() as conn:
            if row is not None:
                if not overwrite:
                    return False
                conn.execute(
                    "UPDATE entities SET vault_id = ?, canonical_name = ?, "
                    "aliases_json = ?, entity_type = ? WHERE entity_id = ?",
                    (
                        record.vault_id,
                        record.canonical_name,
                        aliases_json,
                        record.entity_type,
                        record.entity_id,
                    ),
                )
                return False
            conn.execute(
                "INSERT INTO entities(entity_id, vault_id, canonical_name, aliases_json, entity_type) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    record.entity_id,
                    record.vault_id,
                    record.canonical_name,
                    aliases_json,
                    record.entity_type,
                ),
            )
            return True

    def list_all_links(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT source_id, target_id, relation_type, strength, created_at "
            "FROM memory_links ORDER BY created_at, source_id, target_id"
        ).fetchall()
        return [dict(row) for row in rows]

    def list_memory_entities(
        self,
        memory_ids: list[str] | None = None,
    ) -> list[dict[str, str]]:
        if memory_ids is None:
            rows = self._conn.execute(
                "SELECT memory_id, entity_id FROM memory_entities "
                "ORDER BY memory_id, entity_id"
            ).fetchall()
        else:
            if not memory_ids:
                return []
            placeholders = ",".join("?" for _ in memory_ids)
            rows = self._conn.execute(
                f"SELECT memory_id, entity_id FROM memory_entities "
                f"WHERE memory_id IN ({placeholders}) ORDER BY memory_id, entity_id",
                memory_ids,
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_link(
        self,
        source_id: str,
        target_id: str,
        relation_type: str | None = None,
    ) -> int:
        with self.transaction() as conn:
            if relation_type is None:
                cur = conn.execute(
                    "DELETE FROM memory_links WHERE source_id = ? AND target_id = ?",
                    (source_id, target_id),
                )
            else:
                cur = conn.execute(
                    "DELETE FROM memory_links WHERE source_id = ? AND target_id = ? "
                    "AND relation_type = ?",
                    (source_id, target_id, relation_type),
                )
            return max(0, cur.rowcount)

    def set_memory_superseded_by(
        self,
        memory_id: str,
        superseded_by: str | None,
    ) -> bool:
        """Set a FK-safe superseded_by pointer after imported rows all exist."""
        if superseded_by is not None and self.get_memory(superseded_by) is None:
            return False
        with self.transaction() as conn:
            cur = conn.execute(
                "UPDATE memories SET superseded_by = ? WHERE memory_id = ?",
                (superseded_by, memory_id),
            )
            return cur.rowcount > 0

    def mark_memory_validated(
        self,
        memory_id: str,
        validated_at: str | None = None,
    ) -> bool:
        now = validated_at or utc_now_iso()
        with self.transaction() as conn:
            cur = conn.execute(
                "UPDATE memories SET last_validated_at = ? WHERE memory_id = ?",
                (now, memory_id),
            )
            return cur.rowcount > 0

    def list_recent_memories(
        self,
        days: int = 7,
        vault_id: str | None = None,
        include_sensitive: bool = False,
    ) -> list[MemoryItem]:
        cutoff = (
            datetime.now(timezone.utc) - timedelta(days=max(0, int(days)))
        ).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        clauses = ["updated_at >= ?"]
        params: list[Any] = [cutoff]
        if vault_id is not None:
            clauses.append("vault_id = ?")
            params.append(vault_id)
        if not include_sensitive:
            clauses.append("privacy_level != ?")
            params.append(PrivacyLevel.SENSITIVE.value)
        rows = self._conn.execute(
            f"SELECT * FROM memories WHERE {' AND '.join(clauses)} "
            "ORDER BY updated_at DESC",
            params,
        ).fetchall()
        return [self._row_to_item(row) for row in rows]

    def list_conflicts_by_status(self, vault_id: str | None = None) -> list[MemoryItem]:
        """Return only conflict_pending rows directly from SQL."""
        if vault_id is None:
            rows = self._conn.execute(
                "SELECT * FROM memories WHERE status = 'conflict_pending' "
                "ORDER BY updated_at DESC"
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM memories WHERE status = 'conflict_pending' "
                "AND vault_id = ? ORDER BY updated_at DESC",
                (vault_id,),
            ).fetchall()
        return [self._row_to_item(row) for row in rows]

    def has_sensitive_memories(self) -> bool:
        row = self._conn.execute(
            "SELECT EXISTS(SELECT 1 FROM memories WHERE privacy_level = 'sensitive')"
        ).fetchone()
        return bool(row[0]) if row is not None else False

    def vault_stats(self, now_iso: str | None = None) -> list[dict[str, Any]]:
        """Per-vault counts used by the first-class ``stats`` CLI command."""
        now_value = now_iso or utc_now_iso()
        rows = self._conn.execute(
            """
            SELECT
                v.vault_id,
                v.parent_vault,
                v.description,
                v.created_at,
                SUM(CASE WHEN m.status = 'active' AND m.valid_to IS NULL
                          AND m.valid_from <= ?
                          AND (m.ttl_expires_at IS NULL OR m.ttl_expires_at > ?)
                         THEN 1 ELSE 0 END) AS active_count,
                SUM(CASE WHEN m.status = 'active' AND m.ttl_expires_at IS NOT NULL
                          AND m.ttl_expires_at <= ? THEN 1 ELSE 0 END) AS expired_count,
                SUM(CASE WHEN m.status = 'conflict_pending' THEN 1 ELSE 0 END) AS conflict_count,
                SUM(CASE WHEN m.status = 'staging' THEN 1 ELSE 0 END) AS staging_count,
                COUNT(m.memory_id) AS total_count,
                (SELECT COUNT(*) FROM ingest_dead_letters d
                 WHERE d.vault_id = v.vault_id) AS dead_letter_count
            FROM vaults v
            LEFT JOIN memories m ON m.vault_id = v.vault_id
            GROUP BY v.vault_id, v.parent_vault, v.description, v.created_at
            ORDER BY v.vault_id
            """,
            (now_value, now_value, now_value),
        ).fetchall()
        return [
            {
                **dict(row),
                "active_count": int(row["active_count"] or 0),
                "expired_count": int(row["expired_count"] or 0),
                "conflict_count": int(row["conflict_count"] or 0),
                "staging_count": int(row["staging_count"] or 0),
                "total_count": int(row["total_count"] or 0),
                "dead_letter_count": int(row["dead_letter_count"] or 0),
            }
            for row in rows
        ]



    def list_all_memories(self) -> list[MemoryItem]:
        rows = self._conn.execute(
            "SELECT * FROM memories ORDER BY created_at, memory_id"
        ).fetchall()
        return [self._row_to_item(row) for row in rows]

    def list_stale_procedural(
        self,
        review_days: int = 90,
        vault_id: str | None = None,
    ) -> list[MemoryItem]:
        cutoff = (
            datetime.now(timezone.utc) - timedelta(days=max(0, int(review_days)))
        ).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        clauses = [
            "status = 'active'",
            "valid_to IS NULL",
            "memory_type = 'procedural'",
            "last_validated_at < ?",
        ]
        params: list[Any] = [cutoff]
        if vault_id is not None:
            clauses.append("vault_id = ?")
            params.append(vault_id)
        rows = self._conn.execute(
            f"SELECT * FROM memories WHERE {' AND '.join(clauses)} "
            "ORDER BY last_validated_at ASC",
            params,
        ).fetchall()
        return [self._row_to_item(row) for row in rows]

    def get_contradicts_counterpart(self, memory_id: str) -> str | None:
        """Return the other endpoint of one contradicts edge, using a point query."""
        row = self._conn.execute(
            """
            SELECT target_id AS other_id FROM memory_links
            WHERE source_id = ? AND relation_type = 'contradicts'
            UNION ALL
            SELECT source_id AS other_id FROM memory_links
            WHERE target_id = ? AND relation_type = 'contradicts'
            LIMIT 1
            """,
            (memory_id, memory_id),
        ).fetchone()
        return str(row["other_id"]) if row is not None else None

    def resolve_conflict_atomic(
        self,
        conflict_id: str,
        decision: str,
        force_pinned: bool = False,
    ) -> dict[str, Any]:
        """Apply a conflict decision and remove its contradicts edge atomically.

        The pinned-original guard is re-checked here as a last line of defense;
        callers must never rely on their own pre-check alone.
        """
        if decision not in {"keep_new", "keep_old", "keep_both"}:
            raise ValueError(f"Unsupported conflict decision: {decision}")

        now = utc_now_iso()
        with self.transaction() as conn:
            conflict = conn.execute(
                "SELECT * FROM memories WHERE memory_id = ?", (conflict_id,)
            ).fetchone()
            if conflict is None:
                raise KeyError(f"Conflict memory not found: {conflict_id}")
            if conflict["status"] != MemoryStatus.CONFLICT_PENDING.value:
                raise ValueError(f"Memory is not conflict_pending: {conflict_id}")

            edge = conn.execute(
                """
                SELECT target_id AS old_id FROM memory_links
                WHERE source_id = ? AND relation_type = 'contradicts'
                UNION ALL
                SELECT source_id AS old_id FROM memory_links
                WHERE target_id = ? AND relation_type = 'contradicts'
                LIMIT 1
                """,
                (conflict_id, conflict_id),
            ).fetchone()
            old_id = edge["old_id"] if edge is not None else None
            old = (
                conn.execute(
                    "SELECT * FROM memories WHERE memory_id = ?", (old_id,)
                ).fetchone()
                if old_id is not None
                else None
            )

            if decision == "keep_new" and old is not None:
                if bool(old["is_pinned"]) and not force_pinned:
                    raise PermissionError(
                        "Refusing to overwrite a pinned memory without force_pinned=True"
                    )
                conn.execute(
                    """
                    UPDATE memories
                    SET valid_to = ?, superseded_by = ?, status = 'deprecated', updated_at = ?
                    WHERE memory_id = ?
                    """,
                    (now, conflict_id, now, old_id),
                )
                inherited_pinned = (
                    1 if bool(old["is_pinned"]) else int(bool(conflict["is_pinned"]))
                )
                conn.execute(
                    """
                    UPDATE memories
                    SET status = 'active', valid_to = NULL, superseded_by = NULL,
                        is_pinned = ?, updated_at = ?, last_validated_at = ?
                    WHERE memory_id = ?
                    """,
                    (inherited_pinned, now, now, conflict_id),
                )
            elif decision == "keep_old":
                conn.execute(
                    """
                    UPDATE memories
                    SET status = 'deprecated', valid_to = ?, superseded_by = ?, updated_at = ?
                    WHERE memory_id = ?
                    """,
                    (now, old_id, now, conflict_id),
                )
                if old_id is not None:
                    conn.execute(
                        """
                        UPDATE memories
                        SET status = 'active', valid_to = NULL, superseded_by = NULL,
                            last_validated_at = ?, updated_at = ?
                        WHERE memory_id = ?
                        """,
                        (now, now, old_id),
                    )
            else:  # keep_both
                conn.execute(
                    """
                    UPDATE memories
                    SET status = 'active', valid_to = NULL, superseded_by = NULL,
                        updated_at = ?, last_validated_at = ?
                    WHERE memory_id = ?
                    """,
                    (now, now, conflict_id),
                )

            if old_id is not None:
                conn.execute(
                    """
                    DELETE FROM memory_links
                    WHERE relation_type = 'contradicts'
                      AND ((source_id = ? AND target_id = ?)
                           OR (source_id = ? AND target_id = ?))
                    """,
                    (conflict_id, old_id, old_id, conflict_id),
                )
            else:
                conn.execute(
                    """
                    DELETE FROM memory_links
                    WHERE relation_type = 'contradicts'
                      AND (source_id = ? OR target_id = ?)
                    """,
                    (conflict_id, conflict_id),
                )

            new_row = conn.execute(
                "SELECT status, valid_to, superseded_by, is_pinned "
                "FROM memories WHERE memory_id = ?",
                (conflict_id,),
            ).fetchone()
            old_row = (
                conn.execute(
                    "SELECT status, valid_to, superseded_by FROM memories WHERE memory_id = ?",
                    (old_id,),
                ).fetchone()
                if old_id is not None
                else None
            )
            self._corpus_version += 1
            return {
                "decision": decision,
                "conflict_id": conflict_id,
                "old_id": old_id,
                "conflict_status": new_row["status"] if new_row is not None else "",
                "conflict_valid_to": new_row["valid_to"] if new_row is not None else None,
                "is_pinned": bool(new_row["is_pinned"]) if new_row is not None else False,
                "old_status": old_row["status"] if old_row is not None else None,
                "old_valid_to": old_row["valid_to"] if old_row is not None else None,
            }

    def iter_all_active_memories(self) -> list[MemoryItem]:
        rows = self._conn.execute(
            "SELECT * FROM memories WHERE status = 'active' AND valid_to IS NULL ORDER BY vault_id, created_at"
        ).fetchall()
        return [self._row_to_item(r) for r in rows]
