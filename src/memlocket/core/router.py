"""Deterministic-first vault router, adaptive personal corpus, and privacy gate."""

from __future__ import annotations

import math
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

from memlocket.core.db import MemoryDB
from memlocket.core.models import (
    MemoryItem,
    MemoryStatus,
    MemoryType,
    PrivacyLevel,
    RouteDecision,
    parse_iso_utc,
)
from memlocket.core.tokenizer import QUERY_STOPWORDS

VAULT_MARKER_FILENAME = ".memlocket-vault"
SESSION_ROUTE_LIMIT = 4096
SESSION_DB_PRUNE_EVERY = 64

# Adaptive corpus thresholds are a small, explicit diagnostic contract.
ADAPTIVE_MIN_SCORE = 0.80
ADAPTIVE_MIN_ABS_WEIGHT = 0.65
ADAPTIVE_MIN_DOMAIN_DF = 2
ADAPTIVE_PRIOR_RATE = 0.05

_INCOGNITO_MARKERS = ("开启无痕", "无痕模式", "别记这件事", "不要记录", "incognito")
DEFAULT_WORK_KEYWORDS = (
    "代码", "报错", "架构", "论文", "实验", "接口", "部署", "单测", "算法", "模型",
    "项目", "会议", "开发", "测试", "数据", "研究", "文档", "设计", "需求", "发布",
    "客户", "服务器", "数据库", "版本", "修复", "排查", "重构",
    "sql", "sqlite", "python", "github", "api", "bug", "pytest", "mcp", "cli",
    "docker", "kubernetes", "postgres", "postgresql", "rust", "release", "patch",
    "review", "deploy", "server",
)
DEFAULT_LIFE_KEYWORDS = (
    "吃什么", "咖啡", "拉面", "外卖", "饮食", "忌口", "过敏", "生病", "作息", "睡眠",
    "音乐", "电影", "朋友", "家里", "旅行", "旅游", "出行", "穿搭", "买衣服", "健身", "运动",
    "周末", "心情", "情绪", "焦虑", "失眠", "难过", "开心", "购物", "聚餐", "口味",
    "coffee", "ramen", "dinner", "lunch", "breakfast", "movie", "music", "travel",
    "workout", "gym", "family", "friend", "sleep", "shopping", "recipe",
)
# Compatibility aliases for callers that introspect the historical constants.
_WORK_KEYWORDS = DEFAULT_WORK_KEYWORDS
_LIFE_KEYWORDS = DEFAULT_LIFE_KEYWORDS


def _keyword_hit(text: str, keyword: str) -> bool:
    term = str(keyword or "").strip().casefold()
    if not term:
        return False
    if term.isascii():
        return re.search(rf"(?<![a-z0-9_]){re.escape(term)}(?![a-z0-9_])", text) is not None
    return term in text


def discover_dir_vault(cwd: str | Path | None) -> str | None:
    """Walk upward from cwd looking for a .memlocket-vault file."""
    if cwd is None:
        return None
    current = Path(cwd).resolve()
    if current.is_file():
        current = current.parent
    for parent in (current, *current.parents):
        marker = parent / VAULT_MARKER_FILENAME
        if marker.is_file():
            for line in marker.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if stripped and not stripped.startswith("#"):
                    return stripped.strip("/")
    return None


def _domain_of(vault_id: str) -> str | None:
    normalized = vault_id.strip("/")
    if normalized == "work" or normalized.startswith("work/"):
        return "work"
    if normalized == "life" or normalized.startswith("life/"):
        return "life"
    return None


class VaultRouter:
    """Routes queries with explicit, directory, personal-corpus, and session layers."""

    def __init__(
        self,
        db: MemoryDB,
        work_keywords: list[str] | tuple[str, ...] | None = None,
        life_keywords: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        self.db = db
        self.work_keywords = tuple(dict.fromkeys([*DEFAULT_WORK_KEYWORDS, *(work_keywords or [])]))
        self.life_keywords = tuple(dict.fromkeys([*DEFAULT_LIFE_KEYWORDS, *(life_keywords or [])]))
        self._session_writes = 0
        # Cache is keyed by (in-process write version, SQLite data_version), so
        # route() refreshes after external commits without re-tokenizing on every call.
        self._corpus_cache: tuple[tuple[int, int], dict[str, float]] | None = None

    # ---- Persistent session sticky state (SQLite is the sole source) ----
    def _touch_session(self, session_id: str, vault_id: str) -> None:
        self.db.upsert_session_route(session_id, vault_id, None, 0)
        self._session_writes += 1
        if self._session_writes % SESSION_DB_PRUNE_EVERY == 0:
            self.db.prune_session_routes(SESSION_ROUTE_LIMIT)

    def _get_session(self, session_id: str) -> str | None:
        record = self.db.get_session_route(session_id)
        if record is None:
            return None
        return str(record.get("primary_vault") or "") or None

    def _get_drift(self, session_id: str) -> tuple[str, int]:
        record = self.db.get_session_route(session_id)
        if record is None:
            return "", 0
        candidate = str(record.get("drift_vault") or "")
        streak = int(record.get("drift_streak") or 0)
        if candidate and streak > 0:
            return candidate, streak
        return "", 0

    def _set_drift(
        self,
        session_id: str,
        primary_vault: str,
        candidate: str,
        streak: int,
    ) -> None:
        self.db.upsert_session_route(session_id, primary_vault, candidate, streak)

    def _pop_drift(self, session_id: str) -> None:
        record = self.db.get_session_route(session_id)
        if record is not None:
            primary = str(record.get("primary_vault") or "")
            if primary:
                self.db.upsert_session_route(session_id, primary, None, 0)

    # ---- Personal corpus adaptive route (Level 1b) ----
    def _corpus_weights(self) -> dict[str, float]:
        version = self.db.corpus_cache_token()
        if self._corpus_cache is not None and self._corpus_cache[0] == version:
            return self._corpus_cache[1]

        df_work: Counter[str] = Counter()
        df_life: Counter[str] = Counter()
        docs_work = 0
        docs_life = 0
        for vault_id, fts_tokens in self.db.iter_non_sensitive_active_domain_tokens():
            domain = _domain_of(vault_id)
            if domain is None:
                continue
            # fts_tokens is already the tokenizer's canonical FTS payload. Split
            # it directly to avoid re-tokenizing and re-expanding every document.
            tokens = {
                token
                for token in str(fts_tokens or "").split()
                if len(token) >= 2 and token not in QUERY_STOPWORDS and not token.isdigit()
            }
            if domain == "work":
                docs_work += 1
                df_work.update(tokens)
            else:
                docs_life += 1
                df_life.update(tokens)

        denom_work = max(1, docs_work)
        denom_life = max(1, docs_life)
        prior_work = ADAPTIVE_PRIOR_RATE * denom_work
        prior_life = ADAPTIVE_PRIOR_RATE * denom_life
        weights: dict[str, float] = {}
        for token in set(df_work) | set(df_life):
            dfw = int(df_work.get(token, 0))
            dfl = int(df_life.get(token, 0))
            if max(dfw, dfl) < ADAPTIVE_MIN_DOMAIN_DF:
                continue
            p_work = (dfw + prior_work) / (denom_work + prior_work)
            p_life = (dfl + prior_life) / (denom_life + prior_life)
            weight = math.log(p_work) - math.log(p_life)
            if abs(weight) >= ADAPTIVE_MIN_ABS_WEIGHT:
                weights[token] = weight
        self._corpus_cache = (version, weights)
        return weights

    def _adaptive_route(self, query: str) -> tuple[str, str | None, bool, float] | None:
        weights = self._corpus_weights()
        if not weights:
            return None
        query_tokens = {
            token
            for token in self.db.tokenizer.tokenize(query)
            if len(token) >= 2 and token not in QUERY_STOPWORDS
        }
        work_score = sum(
            weight for token, weight in weights.items() if weight > 0 and token in query_tokens
        )
        life_score = sum(
            -weight for token, weight in weights.items() if weight < 0 and token in query_tokens
        )
        if work_score >= ADAPTIVE_MIN_SCORE and life_score >= ADAPTIVE_MIN_SCORE:
            if work_score >= life_score:
                primary, secondary = "work", "life"
            else:
                primary, secondary = "life", "work"
            confidence = min(0.90, 0.65 + 0.04 * (work_score + life_score))
            return primary, secondary, True, confidence
        net_score = work_score - life_score
        if abs(net_score) < ADAPTIVE_MIN_SCORE:
            return None
        primary = "work" if net_score > 0 else "life"
        confidence = min(0.90, 0.65 + 0.08 * abs(net_score))
        return primary, None, False, confidence

    def explain_corpus_profile(self, top_n: int = 20) -> dict[str, object]:
        """Expose learned domain tokens for audit without ever reading sensitive rows."""
        weights = self._corpus_weights()
        cap = max(1, min(int(top_n), 200))
        work = sorted(
            ((token, weight) for token, weight in weights.items() if weight > 0),
            key=lambda pair: (-pair[1], pair[0]),
        )[:cap]
        life = sorted(
            ((token, weight) for token, weight in weights.items() if weight < 0),
            key=lambda pair: (-abs(pair[1]), pair[0]),
        )[:cap]
        return {
            "corpus_version": int(getattr(self.db, "_corpus_version", 0)),
            "work": [token for token, _ in work],
            "life": [token for token, _ in life],
            "weights": {
                "work": {token: round(weight, 6) for token, weight in work},
                "life": {token: round(weight, 6) for token, weight in life},
            },
        }

    def route(
        self,
        query: str,
        vault_id: str | None = None,
        cwd: str | Path | None = None,
        session_id: str | None = None,
        mixed_secondary: str | None = None,
        incognito: bool = False,
    ) -> RouteDecision:
        query_lower = (query or "").casefold()
        is_incognito = incognito or any(marker in query_lower for marker in _INCOGNITO_MARKERS)

        if vault_id:
            primary = vault_id.strip("/")
            self.db.ensure_vault(primary)
            secondary = (mixed_secondary or "").strip("/") or None
            is_mixed = bool(secondary and secondary != primary)
            if secondary:
                self.db.ensure_vault(secondary)
            if session_id:
                self._touch_session(session_id, primary)
            return RouteDecision(
                primary_vault=primary,
                secondary_vault=secondary if is_mixed else None,
                is_mixed=is_mixed,
                is_incognito=is_incognito,
                confidence=1.0,
                source="explicit",
                allowed_vaults=self._build_allowed_vaults(primary, secondary if is_mixed else None),
            )

        # Directory binding takes precedence over every inferred level.
        dir_vault = discover_dir_vault(cwd)
        if dir_vault:
            self.db.ensure_vault(dir_vault)
            secondary = (mixed_secondary or "").strip("/") or None
            is_mixed = bool(secondary and secondary != dir_vault)
            if secondary:
                self.db.ensure_vault(secondary)
            if session_id:
                self._touch_session(session_id, dir_vault)
            return RouteDecision(
                primary_vault=dir_vault,
                secondary_vault=secondary if is_mixed else None,
                is_mixed=is_mixed,
                is_incognito=is_incognito,
                confidence=1.0,
                source="dir_binding",
                allowed_vaults=self._build_allowed_vaults(dir_vault, secondary if is_mixed else None),
            )

        work_hits = sum(1 for keyword in self.work_keywords if _keyword_hit(query_lower, keyword))
        life_hits = sum(1 for keyword in self.life_keywords if _keyword_hit(query_lower, keyword))

        candidate: str | None = None
        secondary: str | None = None
        is_mixed = False
        confidence = 0.6
        source = "fallback"

        if work_hits > 0 and life_hits > 0:
            is_mixed = True
            if work_hits >= life_hits:
                candidate, secondary = "work", "life"
            else:
                candidate, secondary = "life", "work"
            confidence = 0.65
            source = "keyword_rule"
        elif work_hits > 0:
            candidate = "work"
            confidence = min(0.95, 0.75 + 0.05 * work_hits)
            source = "keyword_rule"
        elif life_hits > 0:
            candidate = "life"
            confidence = min(0.95, 0.75 + 0.05 * life_hits)
            source = "keyword_rule"
        else:
            adaptive = self._adaptive_route(query)
            if adaptive is not None:
                candidate, secondary, is_mixed, confidence = adaptive
                source = "adaptive_corpus"

        if session_id:
            sticky = self._get_session(session_id)
            if sticky is not None:
                if candidate is None:
                    return RouteDecision(
                        primary_vault=sticky,
                        is_mixed=False,
                        is_incognito=is_incognito,
                        confidence=0.85,
                        source="session_sticky",
                        allowed_vaults=self._build_allowed_vaults(sticky, None),
                    )
                if not is_mixed and candidate != sticky:
                    previous_candidate, streak = self._get_drift(session_id)
                    streak = streak + 1 if previous_candidate == candidate else 1
                    if streak < 2:
                        self._set_drift(session_id, sticky, candidate, streak)
                        return RouteDecision(
                            primary_vault=sticky,
                            is_mixed=False,
                            is_incognito=is_incognito,
                            confidence=0.80,
                            source="session_sticky",
                            allowed_vaults=self._build_allowed_vaults(sticky, None),
                        )
                    self._touch_session(session_id, candidate)
                elif candidate == sticky:
                    self._pop_drift(session_id)

        primary = candidate or "work"
        if session_id and not is_mixed:
            self._touch_session(session_id, primary)

        return RouteDecision(
            primary_vault=primary,
            secondary_vault=secondary,
            is_mixed=is_mixed,
            is_incognito=is_incognito,
            confidence=confidence,
            source=source,
            allowed_vaults=self._build_allowed_vaults(primary, secondary),
        )

    def _build_allowed_vaults(self, primary: str, secondary: str | None) -> list[str]:
        ancestors = self.db.get_vault_ancestors(primary)
        ordered = [primary, *ancestors, "shared"]
        if secondary:
            ordered.append(secondary)
        return list(dict.fromkeys(ordered))


def check_hard_gate(
    item: MemoryItem,
    route: RouteDecision,
    ancestors: set[str],
    now_utc: datetime,
) -> tuple[bool, str | None]:
    """Deterministic SQLite-backed hard gate; never delegates to an LLM."""
    if item.status == MemoryStatus.DEPRECATED:
        return False, "SUPERSEDED" if item.superseded_by else "DEPRECATED"
    if item.status == MemoryStatus.ARCHIVED:
        return False, "ARCHIVED"
    if item.status == MemoryStatus.CONFLICT_PENDING:
        return False, "CONFLICT_PENDING"
    if item.status == MemoryStatus.STAGING:
        return False, "STAGING_ONLY"

    if item.valid_to is not None and parse_iso_utc(item.valid_to) <= now_utc:
        return False, "SUPERSEDED" if item.superseded_by else "EXPIRED_VALIDITY"
    if parse_iso_utc(item.valid_from) > now_utc:
        return False, "NOT_YET_VALID"

    if item.ttl_expires_at is not None and parse_iso_utc(item.ttl_expires_at) <= now_utc:
        return False, "EXPIRED_TTL"

    if item.privacy_level == PrivacyLevel.SENSITIVE:
        if route.is_mixed or item.vault_id != route.primary_vault:
            return False, "BLOCKED_BY_PRIVACY_GATE"

    if item.vault_id == route.primary_vault or item.vault_id == "shared":
        return True, None
    if item.vault_id in ancestors:
        if item.memory_type == MemoryType.PROCEDURAL or item.is_pinned:
            return True, None
        return False, "BLOCKED_BY_VAULT"
    if route.is_mixed and route.secondary_vault and item.vault_id == route.secondary_vault:
        return True, None
    return False, "BLOCKED_BY_VAULT"


__all__ = [
    "DEFAULT_LIFE_KEYWORDS",
    "DEFAULT_WORK_KEYWORDS",
    "VaultRouter",
    "check_hard_gate",
    "discover_dir_vault",
]

