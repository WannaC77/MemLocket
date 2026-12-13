"""Core data models, enums, ULID generator, evolution math, and pack schemas."""

from __future__ import annotations

import math
import os
import time
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

_CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"

# Single source of truth for the WP7 mention-evolution and ranking budget.
HALF_LIFE_MENTION_EMA_DAYS = 14.0
MAX_MENTION_EMA = 20.0
FREQ_BOOST_MAX = 0.35
FREQ_EMA_SATURATION = 5.0


def generate_ulid(ts_ms: int | None = None) -> str:
    """Generate a lexicographically sortable 26-char Crockford Base32 ULID."""
    if ts_ms is None:
        ts_ms = int(time.time() * 1000)
    ts_chars: list[str] = []
    val = ts_ms
    for _ in range(10):
        ts_chars.append(_CROCKFORD[val & 31])
        val >>= 5
    ts_part = "".join(reversed(ts_chars))

    rand_int = int.from_bytes(os.urandom(10), "big")
    rand_chars: list[str] = []
    for _ in range(16):
        rand_chars.append(_CROCKFORD[rand_int & 31])
        rand_int >>= 5
    return ts_part + "".join(reversed(rand_chars))


def utc_now_iso() -> str:
    """Return ISO-8601 UTC timestamp with Z suffix."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def parse_iso_utc(ts: str) -> datetime:
    """Parse ISO-8601 UTC timestamp string safely."""
    if ts.endswith("Z"):
        ts = ts[:-1] + "+00:00"
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class MemoryType(str, Enum):
    SEMANTIC = "semantic"
    EPISODIC = "episodic"
    PROCEDURAL = "procedural"


class PrivacyLevel(str, Enum):
    PUBLIC = "public"
    NORMAL = "normal"
    SENSITIVE = "sensitive"


class MemoryStatus(str, Enum):
    STAGING = "staging"
    ACTIVE = "active"
    CONFLICT_PENDING = "conflict_pending"
    ARCHIVED = "archived"
    DEPRECATED = "deprecated"


class MemoryItem(BaseModel):
    memory_id: str = Field(default_factory=generate_ulid)
    vault_id: str = "work"
    memory_type: MemoryType = MemoryType.SEMANTIC
    privacy_level: PrivacyLevel = PrivacyLevel.NORMAL
    status: MemoryStatus = MemoryStatus.ACTIVE

    content: str
    context_scope: str = ""
    is_pinned: bool = False
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)

    valid_from: str = Field(default_factory=utc_now_iso)
    valid_to: str | None = None
    superseded_by: str | None = None
    ttl_expires_at: str | None = None

    source_session: str = ""
    source_msg_id: str = ""
    raw_excerpt: str = ""
    write_reason: str = ""

    # Retrieval exposure is deliberately separate from real conversational mention.
    recall_count: int = 0
    last_recalled_at: str | None = None
    mention_count: int = 0
    mention_ema: float = 0.0
    last_mentioned_at: str | None = None
    last_validated_at: str = Field(default_factory=utc_now_iso)
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    schema_version: int = 3
    entities: list[str] = Field(default_factory=list)


class EntityRecord(BaseModel):
    entity_id: str = Field(default_factory=generate_ulid)
    vault_id: str
    canonical_name: str
    aliases: list[str] = Field(default_factory=list)
    entity_type: str = "other"


class RouteDecision(BaseModel):
    primary_vault: str
    secondary_vault: str | None = None
    is_mixed: bool = False
    is_incognito: bool = False
    confidence: float = 1.0
    source: str = "explicit"  # explicit / dir_binding / session_sticky / keyword_rule / adaptive_corpus / fallback
    allowed_vaults: list[str] = Field(default_factory=list)


class SelectedTrace(BaseModel):
    memory_id: str
    vault_id: str
    layer: str  # l0_pinned / l0_staging / l1_rrf / l1_1hop
    memory_type: str
    score: float
    decay: float
    ranks: dict[str, int] = Field(default_factory=dict)
    tokens_est: int
    reason: str
    recall_count: int = 0
    mention_count: int = 0
    mention_ema: float = 0.0
    freq_boost: float = 1.0


class ExcludedTrace(BaseModel):
    memory_id: str
    vault_id: str
    reason: str  # BLOCKED_BY_PRIVACY_GATE / BLOCKED_BY_VAULT / EXPIRED_TTL / SUPERSEDED / DEPRECATED / ARCHIVED / DUPLICATE / BUDGET_EXCEEDED
    # Non-sensitive exclusions may carry a short UI preview. Sensitive rows
    # always leave this null so the audit report never becomes a leak channel.
    content_preview: str | None = None


class ContextPackReport(BaseModel):
    vault: str
    mode: str  # hybrid_rrf / fts_only_degraded
    degraded_reason: str | None = None
    is_mixed: bool = False
    route_source: str = "explicit"
    latency_ms: float = 0.0
    tokens_used: dict[str, int] = Field(default_factory=dict)
    selected: list[SelectedTrace] = Field(default_factory=list)
    excluded: list[ExcludedTrace] = Field(default_factory=list)
    conflicts_pending: list[dict[str, Any]] = Field(default_factory=list)
    needs_review_ids: list[str] = Field(default_factory=list)
    pin_suggestions: list[dict[str, Any]] = Field(default_factory=list)


class ContextPack(BaseModel):
    l0_items: list[MemoryItem] = Field(default_factory=list)
    l1_items: list[MemoryItem] = Field(default_factory=list)
    conflict_items: list[MemoryItem] = Field(default_factory=list)
    rendered_context: str = ""
    report: ContextPackReport


def compute_effective_mention_ema(
    mention_ema: float,
    last_mentioned_at: str | None,
    now_utc: datetime,
) -> float:
    """Decay a real-mention EMA by its physical 14-day half-life."""
    if mention_ema <= 0.0:
        return 0.0
    if last_mentioned_at:
        last = parse_iso_utc(last_mentioned_at)
        delta_days = max(0.0, (now_utc - last).total_seconds() / 86400.0)
    else:
        delta_days = 0.0
    return float(mention_ema) * (2.0 ** (-delta_days / HALF_LIFE_MENTION_EMA_DAYS))


def compute_freq_boost(item: MemoryItem, now_utc: datetime) -> float:
    """Bounded log-saturating boost sourced only from real conversational mentions."""
    effective = compute_effective_mention_ema(
        item.mention_ema, item.last_mentioned_at, now_utc
    )
    if effective <= 0.0:
        return 1.0
    saturated = min(
        1.0,
        math.log1p(effective) / math.log1p(FREQ_EMA_SATURATION),
    )
    return 1.0 + FREQ_BOOST_MAX * saturated

