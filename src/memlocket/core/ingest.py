"""Week 2 two-stage ingest: local fast filter, bounded recall, and guarded consolidation."""

from __future__ import annotations

import json
import logging
import re
import time
import unicodedata
from typing import TYPE_CHECKING, Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from memlocket.core.db import MemoryDB
from memlocket.core.llm import OpenAICompatLLM, extract_json_loose
from memlocket.core.models import (
    HALF_LIFE_MENTION_EMA_DAYS,
    MAX_MENTION_EMA,
    EntityRecord,
    MemoryItem,
    MemoryStatus,
    MemoryType,
    PrivacyLevel,
    compute_effective_mention_ema,
    utc_now_iso,
)

_LOGGER = logging.getLogger(__name__)

if TYPE_CHECKING:
    from memlocket.core.vector import Embedder, VectorIndex
    from memlocket.sdk import MemLocket


# ---------------------------------------------------------------------------
# Local front-door prefilter (zero LLM calls)
# ---------------------------------------------------------------------------

_NO_WRITE_TERMS = (
    "别记这件事",
    "别记",
    "不要记录",
    "不要记",
    "别记录",
    "帮朋友问",
    "帮同事问",
    "帮别人问",
    "开启无痕",
    "无痕模式",
    "incognito",
    "don't remember",
    "don’t remember",
    "do not remember",
)
_NO_WRITE_RE = re.compile("|".join(re.escape(x) for x in _NO_WRITE_TERMS), re.IGNORECASE)

_CORRECTION_TERMS = (
    "以后一律",
    "以后都",
    "不要再",
    "别再",
    "不要用",
    "千万别",
    "记住下次",
    "记住以后",
    "别用",
    "改用",
    "严禁",
    "务必",
    "默认都",
    "必须优先",
    "from now on",
    "always use",
    "always ",
    "never use",
    "never again",
    "don't ever",
    "stop doing",
)
_CORRECTION_RE = re.compile("|".join(re.escape(x) for x in _CORRECTION_TERMS), re.IGNORECASE)

_NOISE_WORDS = {
    "好",
    "好的",
    "好吧",
    "好呀",
    "好嘞",
    "好的呢",
    "收到",
    "收到啦",
    "谢谢",
    "谢谢你",
    "感谢",
    "辛苦了",
    "嗯",
    "嗯嗯",
    "嗯好",
    "哦",
    "哦哦",
    "哈哈",
    "哈哈哈",
    "你好",
    "您好",
    "早安",
    "晚安",
    "再见",
    "拜拜",
    "可以",
    "可以的",
    "行",
    "行吧",
    "是",
    "知道了",
    "明白",
    "明白了",
    "懂了",
    "了解",
    "没事",
    "没关系",
    "没问题",
    "不客气",
    "太好了",
    "那就这样",
    "ok",
    "okay",
    "thanks",
    "thankyou",
    "thx",
    "ty",
    "np",
    "sure",
    "yep",
    "alright",
    "gotit",
    "soundsgood",
    "hello",
    "hi",
    "morning",
    "night",
    "goodnight",
}

_SHORT_TERM_RULES: tuple[tuple[tuple[str, ...], float, str], ...] = (
    (("今天", "今晚", "今日", "今儿", "today", "tonight"), 24.0, "short_term_today"),
    (
        ("明天", "明日", "临时", "本次", "这次", "暂时", "temporarily"),
        48.0,
        "short_term_temporary",
    ),
    (("这周", "本周", "这几天", "this week"), 168.0, "short_term_this_week"),
)


def _strip_punctuation_and_space(text: str) -> str:
    chars: list[str] = []
    for ch in text:
        if ch.isspace():
            continue
        if unicodedata.category(ch).startswith(("P", "Z", "C")):
            continue
        chars.append(ch)
    return "".join(chars).casefold()


def _is_noise_segment(text: str) -> bool:
    normalized = _strip_punctuation_and_space(text)
    if not normalized:
        return True
    if normalized in _NOISE_WORDS:
        return True
    # Allow short compound acknowledgments made 100% of pure noise tokens
    # (e.g. "好的谢谢", "收到，没问题", "嗯嗯好的收到") without swallowing real facts.
    n = len(normalized)
    if n > 12:
        return False
    dp = [False] * (n + 1)
    dp[0] = True
    for i in range(n):
        if not dp[i]:
            continue
        for j in range(i + 1, min(n, i + 10) + 1):
            if normalized[i:j] in _NOISE_WORDS:
                dp[j] = True
    return dp[n]


class PrefilterResult(BaseModel):
    action: Literal["no_write", "skip_noise", "ingest"]
    reason: str
    short_term_hint: bool = False
    default_ttl_hours: float | None = None
    correction_hint: bool = False


def prefilter_turn(user_text: str, assistant_text: str = "") -> PrefilterResult:
    """Classify the user's turn locally in well under 5 ms; never calls an LLM.

    Assistant wording is never used for no-write or TTL gating: a reply such as
    "今天" or "别记" must not erase or shorten a long-term user fact.
    """
    raw_user_text = user_text or ""
    correction_hint = _CORRECTION_RE.search(raw_user_text) is not None
    raw_assistant_text = assistant_text or ""

    if _NO_WRITE_RE.search(raw_user_text):
        return PrefilterResult(
            action="no_write",
            reason="explicit_no_write_or_proxy_question",
            correction_hint=correction_hint,
        )

    segments = [
        part.strip()
        for part in (raw_user_text, raw_assistant_text)
        if part.strip()
    ]
    if not segments or all(_is_noise_segment(part) for part in segments):
        return PrefilterResult(
            action="skip_noise",
            reason="pure_greeting_or_empty",
            correction_hint=correction_hint,
        )

    lowered = raw_user_text.casefold()
    for terms, ttl_hours, reason in _SHORT_TERM_RULES:
        if any(term in lowered for term in terms):
            return PrefilterResult(
                action="ingest",
                reason=reason,
                short_term_hint=True,
                default_ttl_hours=ttl_hours,
                correction_hint=correction_hint,
            )

    return PrefilterResult(
        action="ingest",
        reason="informative_turn",
        correction_hint=correction_hint,
    )


# ---------------------------------------------------------------------------
# Strict LLM-plan schemas (Pydantic is the structural trust boundary)
# ---------------------------------------------------------------------------


class EntityDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    canonical_name: str = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)
    entity_type: str = "other"


class LinkDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_memory_id: str = Field(min_length=1)
    relation_type: str = "related_to"
    strength: float = Field(default=0.8, ge=0.0, le=1.0)


class IngestOperation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["ADD", "UPDATE", "MERGE", "IGNORE"]
    target_memory_id: str | None = None
    content: str = ""
    memory_type: MemoryType = MemoryType.SEMANTIC
    privacy_level: PrivacyLevel = PrivacyLevel.NORMAL
    context_scope: str = ""
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    ttl_hours: float | None = Field(default=None, ge=0.0)
    entities: list[EntityDraft] = Field(default_factory=list)
    links: list[LinkDraft] = Field(default_factory=list)
    reason: str = ""

    @model_validator(mode="after")
    def _target_required_for_mutation(self) -> "IngestOperation":
        if self.action in {"UPDATE", "MERGE"} and not (self.target_memory_id or "").strip():
            raise ValueError(f"{self.action} requires target_memory_id")
        return self

    @property
    def target_id(self) -> str | None:
        target = (self.target_memory_id or "").strip()
        return target or None


class IngestPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operations: list[IngestOperation] = Field(default_factory=list)


class OperationOutcome(BaseModel):
    index: int
    action: str
    status: Literal["executed", "downgraded", "ignored", "rejected"]
    reason: str = ""
    memory_id: str | None = None
    link_targets: list[str] = Field(default_factory=list)
    link_rejections: list[str] = Field(default_factory=list)
    error: str = ""


class IngestResult(BaseModel):
    status: str
    vault_id: str = ""
    prefilter: PrefilterResult | None = None
    operations: list[OperationOutcome] = Field(default_factory=list)
    executed_count: int = 0
    downgraded_count: int = 0
    ignored_count: int = 0
    rejected_count: int = 0
    rejected_reasons: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    staging_cleaned: int = 0
    recall_errors: list[str] = Field(default_factory=list)
    llm_attempts: int = 0
    llm_meta: dict[str, Any] = Field(default_factory=dict)
    audit_log_id: str = ""
    dead_letter_id: str = ""
    error: str = ""


class ChatJSONLLM(Protocol):
    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        ...


# ---------------------------------------------------------------------------
# Bounded candidate recall (union, never intersection)
# ---------------------------------------------------------------------------


def gather_conflict_candidates(
    db: "MemoryDB | MemLocket",
    text: str,
    vault_id: str,
    *,
    embedder: "Embedder | None" = None,
    vector_index: "VectorIndex | None" = None,
    recall_errors: list[str] | None = None,
) -> tuple[list[MemoryItem], list[EntityRecord]]:
    """Recall at most 15 active candidates, strictly scoped to one vault."""
    if hasattr(db, "db") and hasattr(db, "embedder"):
        sdk = db
        db = sdk.db  # type: ignore[assignment]
        embedder = embedder or sdk.embedder
        vector_index = vector_index or sdk.vector_index

    vault_id = vault_id.strip("/")
    now_iso = utc_now_iso()
    active_scope_ids = db.get_active_memory_ids([vault_id], now_iso)
    ordered_ids: list[str] = []

    def add_ids(ids: list[str]) -> None:
        for memory_id in ids:
            if memory_id in active_scope_ids and memory_id not in ordered_ids:
                ordered_ids.append(memory_id)

    def record_recall_error(channel: str, exc: Exception) -> None:
        message = f"{channel}_recall_failed: {type(exc).__name__}: {exc}"
        if recall_errors is not None:
            recall_errors.append(message)
        _LOGGER.warning(message, exc_info=True)

    try:
        add_ids(
            [
                mid
                for mid, _score in db.fts_search(
                    text,
                    limit=10,
                    vault_ids=[vault_id],
                    active_only=True,
                    now_iso=now_iso,
                )
            ]
        )
    except Exception as exc:
        record_recall_error("fts", exc)

    try:
        entity_ids = db.find_matching_entity_ids(text, [vault_id])
        if entity_ids:
            add_ids(
                db.entity_search(
                    entity_ids,
                    limit=10,
                    vault_ids=[vault_id],
                    active_only=True,
                    now_iso=now_iso,
                )
            )
    except Exception as exc:
        record_recall_error("entity", exc)

    if embedder is not None and vector_index is not None:
        try:
            query_vector = embedder.embed([text])[0]
            add_ids(
                [
                    mid
                    for mid, _score in vector_index.search(
                        query_vector,
                        top_k=10,
                        allowed_ids=active_scope_ids,
                    )
                ]
            )
        except Exception as exc:
            record_recall_error("vector", exc)

    by_id = db.get_memories_by_ids(ordered_ids)
    candidates: list[MemoryItem] = []
    for memory_id in ordered_ids:
        item = by_id.get(memory_id)
        if item is None:
            continue
        if memory_id not in active_scope_ids:
            continue
        candidates.append(item)
        if len(candidates) >= 15:
            break

    entities = db.list_entities_in_vault(vault_id, limit=30)
    return candidates, entities



# ---------------------------------------------------------------------------
# Consolidation engine
# ---------------------------------------------------------------------------


_SYSTEM_PROMPT = """你是 MemLocket 的记忆归并器。你必须只输出一个 JSON 对象，格式严格为：
{"operations": [{"action": "ADD|UPDATE|MERGE|IGNORE", "target_memory_id": "...", "content": "...", "memory_type": "semantic|episodic|procedural", "privacy_level": "public|normal|sensitive", "context_scope": "...", "confidence": 0.0, "ttl_hours": null, "entities": [{"canonical_name": "...", "aliases": [], "entity_type": "other"}], "links": [{"target_memory_id": "...", "relation_type": "related_to", "strength": 0.8}], "reason": "..."}]}

规则：
1. 只可引用输入 existing_candidates 中出现的 target_memory_id；UPDATE/MERGE 必须给 target_memory_id。
2. 对长期偏好、事实、计划的变化使用 UPDATE；对同一对象补充细节使用 MERGE；重复确认使用 IGNORE；全新信息使用 ADD。
3. 临时状态不得伪装成长期偏好；不知道时宁可不写，不要编造。
4. 不要输出 Markdown、解释或 JSON 之外的内容。
5. 代码层会独立执行跨 Vault、置顶、短期 TTL、隐私混并等安全闸门；你的输出不能绕过它们。
"""


def _compose_conversation(user_text: str, assistant_text: str) -> str:
    if assistant_text.strip():
        return f"User: {user_text}\nAssistant: {assistant_text}"
    return user_text




MERGE_EXCERPT_MAX_CHARS = 4000
MERGE_EXCERPT_MAX_SEGMENTS = 10
MERGE_SOURCE_MSG_MAX_IDS = 20


def _append_bounded_merge_excerpt(existing: str, incoming: str) -> str:
    """Keep at most the latest 10 segments and 4000 characters of raw excerpt."""
    segments = [part.strip() for part in (existing or "").split("\n---\n") if part.strip()]
    if (incoming or "").strip():
        segments.append(incoming.strip())
    bounded = segments[-MERGE_EXCERPT_MAX_SEGMENTS:]
    return "\n---\n".join(bounded)[-MERGE_EXCERPT_MAX_CHARS:]


def _append_unique_source_msg_id(existing: str, incoming: str) -> str:
    """Deduplicate provenance IDs and retain only the most recent 20."""
    ids: list[str] = []
    for value in (existing or "").splitlines():
        candidate = value.strip()
        if candidate and candidate not in ids:
            ids.append(candidate)
    new_id = (incoming or "").strip()
    if new_id and new_id not in ids:
        ids.append(new_id)
    return "\n".join(ids[-MERGE_SOURCE_MSG_MAX_IDS:])


class ConsolidationEngine:
    """Two-stage ingest orchestrator with code-level fail-safe execution."""

    def __init__(self, sdk: "MemLocket", llm: Any | None = None) -> None:
        self.sdk = sdk
        self.db = sdk.db
        self.llm: Any = llm if llm is not None else OpenAICompatLLM()

    def ingest_turn(
        self,
        user_text: str,
        assistant_text: str = "",
        vault_id: str | None = None,
        cwd: str | None = None,
        session_id: str | None = None,
        source_msg_id: str = "",
        source_session: str | None = None,
    ) -> IngestResult:
        if session_id is None:
            session_id = source_session
        started = time.perf_counter()
        prefilter = prefilter_turn(user_text, assistant_text)

        route = None
        if vault_id is not None and vault_id.strip("/"):
            resolved_vault = vault_id.strip("/")
        else:
            route = self.sdk.router.route(
                query=user_text,
                vault_id=vault_id,
                cwd=cwd,
                session_id=session_id,
            )
            resolved_vault = (route.primary_vault or "work").strip("/")

        if prefilter.action == "ingest" and route is not None and route.is_incognito:
            prefilter = PrefilterResult(
                action="no_write",
                reason="router_incognito_gate",
                short_term_hint=False,
                default_ttl_hours=None,
                correction_hint=prefilter.correction_hint,
            )

        if prefilter.action in {"no_write", "skip_noise"}:
            return self._finish_frontdoor(
                prefilter=prefilter,
                vault_id=resolved_vault,
                session_id=session_id or "",
                started=started,
            )

        conversation = _compose_conversation(user_text, assistant_text)
        recall_errors: list[str] = []
        candidates, entities = gather_conflict_candidates(
            self.db,
            conversation,
            resolved_vault,
            embedder=self.sdk.embedder,
            vector_index=self.sdk.vector_index,
            recall_errors=recall_errors,
        )

        plan, llm_meta, llm_attempts, parse_error = self._request_plan(
            user_text=user_text,
            assistant_text=assistant_text,
            vault_id=resolved_vault,
            prefilter=prefilter,
            candidates=candidates,
            entities=entities,
        )

        if plan is None:
            payload = {
                "user_text": user_text,
                "assistant_text": assistant_text,
                "vault_id": resolved_vault,
                "source_session": session_id or "",
                "source_msg_id": source_msg_id,
                "prefilter": prefilter.model_dump(mode="json"),
            }
            dead_id = self.db.insert_dead_letter(
                vault_id=resolved_vault,
                source_session=session_id or "",
                raw_payload=json.dumps(payload, ensure_ascii=False),
                error_msg=parse_error,
            )
            latency_ms = (time.perf_counter() - started) * 1000.0
            result = IngestResult(
                status="dead_lettered",
                vault_id=resolved_vault,
                prefilter=prefilter,
                latency_ms=latency_ms,
                recall_errors=recall_errors,
                llm_attempts=llm_attempts,
                llm_meta=llm_meta,
                dead_letter_id=dead_id,
                error=parse_error,
            )
            result.audit_log_id = self.db.write_audit_log(
                event_type="ingest",
                vault_id=resolved_vault,
                query_text=user_text,
                report_dict=result.model_dump(mode="json"),
                latency_ms=latency_ms,
            )
            return result

        outcomes: list[OperationOutcome] = []
        unexpected_errors = 0
        dead_ids: list[str] = []
        dead_letter_errors: list[str] = []
        for index, operation in enumerate(plan.operations):
            outcome, was_unexpected = self._execute_operation(
                index=index,
                operation=operation,
                vault_id=resolved_vault,
                prefilter=prefilter,
                user_text=user_text,
                conversation=conversation,
                session_id=session_id or "",
                source_msg_id=source_msg_id,
            )
            outcomes.append(outcome)
            if was_unexpected:
                unexpected_errors += 1
                try:
                    dead_ids.append(
                        self.db.insert_dead_letter(
                            vault_id=resolved_vault,
                            source_session=session_id or "",
                            raw_payload=json.dumps(
                                {
                                    "user_text": user_text,
                                    "assistant_text": assistant_text,
                                    "operation": operation.model_dump(mode="json"),
                                },
                                ensure_ascii=False,
                            ),
                            error_msg=outcome.error,
                        )
                    )
                except Exception as dead_exc:
                    dead_letter_errors.append(
                        "dead_letter_write_failed: "
                        f"{type(dead_exc).__name__}: {dead_exc}"
                    )

        # A consolidated turn is a real conversational signal: reinforce only
        # same-vault entity hits and then grow privacy-clean co-occurrence edges.
        direct_ids = list(
            dict.fromkeys(
                outcome.memory_id
                for outcome in outcomes
                if outcome.memory_id and outcome.status != "rejected"
            )
        )
        entity_hit_ids: list[str] = []
        if prefilter.action == "ingest":
            matched_entity_ids = self.db.find_matching_entity_ids(
                user_text, [resolved_vault]
            )
            entity_hit_ids = self.db.entity_search(
                matched_entity_ids,
                limit=5,
                vault_ids=[resolved_vault],
                active_only=True,
                now_iso=utc_now_iso(),
            )
        direct_set = set(direct_ids)
        entity_mention_ids = [
            memory_id for memory_id in entity_hit_ids if memory_id not in direct_set
        ]
        if entity_mention_ids:
            self.db.record_memory_mention(entity_mention_ids, weight=0.35)

        cooccurrence_ids: list[str] = []
        combined_ids = list(dict.fromkeys([*direct_ids, *entity_hit_ids]))
        combined_items = self.db.get_memories_by_ids(combined_ids)
        for memory_id in combined_ids:
            item = combined_items.get(memory_id)
            if (
                item is not None
                and item.vault_id == resolved_vault
                and item.status == MemoryStatus.ACTIVE
                and item.valid_to is None
            ):
                cooccurrence_ids.append(memory_id)
            if len(cooccurrence_ids) >= 4:
                break
        if len(cooccurrence_ids) >= 2:
            self.db.reinforce_cooccurrence_links(cooccurrence_ids)

        staging_cleaned = 0
        if session_id and unexpected_errors == 0:
            staging_cleaned = self.db.delete_staging_by_session(resolved_vault, session_id)

        executed = sum(o.status == "executed" for o in outcomes)
        downgraded = sum(o.status == "downgraded" for o in outcomes)
        ignored = sum(o.status == "ignored" for o in outcomes)
        rejected = sum(o.status == "rejected" for o in outcomes)
        rejected_reasons = [o.reason for o in outcomes if o.status == "rejected" and o.reason]
        status = "success"
        if unexpected_errors and (executed + downgraded + ignored == 0):
            status = "dead_lettered"
        elif unexpected_errors:
            status = "partial"

        latency_ms = (time.perf_counter() - started) * 1000.0
        result = IngestResult(
            status=status,
            vault_id=resolved_vault,
            prefilter=prefilter,
            operations=outcomes,
            executed_count=executed,
            downgraded_count=downgraded,
            ignored_count=ignored,
            rejected_count=rejected,
            rejected_reasons=rejected_reasons,
            latency_ms=latency_ms,
            staging_cleaned=staging_cleaned,
            recall_errors=recall_errors,
            llm_attempts=llm_attempts,
            llm_meta=llm_meta,
            dead_letter_id=dead_ids[0] if dead_ids else "",
            error="; ".join(
                [o.error for o in outcomes if o.error] + dead_letter_errors
            ),
        )
        result.audit_log_id = self.db.write_audit_log(
            event_type="ingest",
            vault_id=resolved_vault,
            query_text=user_text,
            report_dict=result.model_dump(mode="json"),
            latency_ms=latency_ms,
        )
        return result

    def consolidate(
        self,
        user_text: str,
        assistant_text: str = "",
        vault_id: str | None = None,
        cwd: str | None = None,
        session_id: str | None = None,
        source_msg_id: str = "",
        source_session: str | None = None,
    ) -> IngestResult:
        """Compatibility alias for callers that name the engine operation consolidate."""
        return self.ingest_turn(
            user_text=user_text,
            assistant_text=assistant_text,
            vault_id=vault_id,
            cwd=cwd,
            session_id=session_id,
            source_msg_id=source_msg_id,
            source_session=source_session,
        )

    def _finish_frontdoor(
        self,
        *,
        prefilter: PrefilterResult,
        vault_id: str,
        session_id: str,
        started: float,
    ) -> IngestResult:
        latency_ms = (time.perf_counter() - started) * 1000.0
        result = IngestResult(
            status=prefilter.action,
            vault_id=vault_id,
            prefilter=prefilter,
            latency_ms=latency_ms,
        )
        # Never persist raw incognito/no-write text in the audit trail.
        result.audit_log_id = self.db.write_audit_log(
            event_type="ingest",
            vault_id=vault_id,
            query_text="",
            report_dict={
                **result.model_dump(mode="json"),
                "source_session": session_id,
                "raw_input_persisted": False,
            },
            latency_ms=latency_ms,
        )
        return result

    def _request_plan(
        self,
        *,
        user_text: str,
        assistant_text: str,
        vault_id: str,
        prefilter: PrefilterResult,
        candidates: list[MemoryItem],
        entities: list[EntityRecord],
    ) -> tuple[IngestPlan | None, dict[str, Any], int, str]:
        prompt_payload = {
            "task": "consolidate_one_turn",
            "vault_id": vault_id,
            "user_text": user_text,
            "assistant_text": assistant_text,
            "prefilter": prefilter.model_dump(mode="json"),
            "existing_candidates": [
                {
                    "memory_id": item.memory_id,
                    "content": item.content,
                    "context_scope": item.context_scope,
                    "memory_type": item.memory_type.value,
                    "privacy_level": item.privacy_level.value,
                    "confidence": item.confidence,
                    "ttl_expires_at": item.ttl_expires_at,
                    "is_pinned": item.is_pinned,
                    "entities": item.entities,
                    "created_at": item.created_at,
                }
                for item in candidates
            ],
            "vault_entities": [
                {
                    "entity_id": entity.entity_id,
                    "canonical_name": entity.canonical_name,
                    "aliases": entity.aliases,
                    "entity_type": entity.entity_type,
                }
                for entity in entities
            ],
        }
        errors: list[str] = []
        last_meta: dict[str, Any] = {}
        for attempt in range(2):
            attempt_payload = dict(prompt_payload)
            if attempt > 0 and errors:
                attempt_payload["retry_context"] = {
                    "attempt": attempt + 1,
                    "previous_failure": errors[-1],
                    "previous_error": errors[-1],
                    "instruction": "修正上一次的 Schema/JSON 错误，只返回严格 JSON。",
                }
            user_prompt = json.dumps(attempt_payload, ensure_ascii=False, indent=2)
            try:
                raw, meta = self.llm.chat_json(
                    _SYSTEM_PROMPT,
                    user_prompt,
                    max_tokens=2048,
                )
                last_meta = meta if isinstance(meta, dict) else {}
                data = extract_json_loose(raw) if isinstance(raw, str) else raw
                plan = IngestPlan.model_validate(data)
                return plan, last_meta, attempt + 1, ""
            except (ValueError, ValidationError, RuntimeError) as exc:
                errors.append(f"attempt {attempt + 1}: {type(exc).__name__}: {exc}")
            except Exception as exc:  # malformed third-party LLM adapters must not crash callers
                errors.append(f"attempt {attempt + 1}: {type(exc).__name__}: {exc}")
        return None, last_meta, 2, " | ".join(errors)

    def _resolve_entity_ids(
        self,
        vault_id: str,
        drafts: list[EntityDraft],
        references: list[EntityRecord],
    ) -> list[str]:
        ids: list[str] = []
        for draft in drafts:
            canonical = draft.canonical_name.strip()
            if not canonical:
                continue
            aliases = sorted({a.strip() for a in draft.aliases if a and a.strip()})
            needle_names = {canonical.casefold(), *(a.casefold() for a in aliases)}

            matched: EntityRecord | None = None
            for reference in references:
                ref_names = {reference.canonical_name.casefold(), *(a.casefold() for a in reference.aliases)}
                if needle_names & ref_names:
                    matched = reference
                    break

            if matched is not None:
                merged_aliases = set(matched.aliases) | set(aliases)
                if canonical.casefold() != matched.canonical_name.casefold():
                    merged_aliases.add(canonical)
                record = self.db.upsert_entity(
                    vault_id=vault_id,
                    canonical_name=matched.canonical_name,
                    aliases=sorted(merged_aliases),
                    entity_type=draft.entity_type or matched.entity_type,
                )
            else:
                record = self.db.upsert_entity(
                    vault_id=vault_id,
                    canonical_name=canonical,
                    aliases=aliases,
                    entity_type=draft.entity_type or "other",
                )

            references = [r for r in references if r.entity_id != record.entity_id]
            references.append(record)
            if record.entity_id not in ids:
                ids.append(record.entity_id)
        return ids

    def _execute_operation(
        self,
        *,
        index: int,
        operation: IngestOperation,
        vault_id: str,
        prefilter: PrefilterResult,
        user_text: str,
        conversation: str,
        session_id: str,
        source_msg_id: str,
    ) -> tuple[OperationOutcome, bool]:
        action = operation.action
        old: MemoryItem | None = None
        effective_context_scope = operation.context_scope.strip() or None
        effective_ttl = operation.ttl_hours
        if effective_ttl is None and prefilter.short_term_hint:
            effective_ttl = prefilter.default_ttl_hours
        short_term_attempt = operation.ttl_hours is not None or prefilter.short_term_hint

        # Validate destructive preconditions before creating any entity side effects.
        if action in {"UPDATE", "MERGE"}:
            assert operation.target_id is not None
            old = self.db.get_memory(operation.target_id)
            if old is None:
                return self._rejected(index, action, "REJECTED_TARGET_NOT_FOUND", operation.target_id), False
            if old.status != MemoryStatus.ACTIVE or old.valid_to is not None:
                return self._rejected(index, action, "REJECTED_TARGET_INACTIVE", operation.target_id), False
            if old.vault_id != vault_id:
                return self._rejected(index, action, "REJECTED_CROSS_VAULT", operation.target_id), False
            old_sensitive = old.privacy_level == PrivacyLevel.SENSITIVE
            op_sensitive = operation.privacy_level == PrivacyLevel.SENSITIVE
            # Privacy may only move upward. This applies to pinned rows too,
            # including the conflict challenger that a pinned MERGE creates.
            if old_sensitive and not op_sensitive:
                return self._rejected(
                    index, action, "REJECTED_PRIVACY_DOWNGRADE", operation.target_id
                ), False
            # A real (unpinned) MERGE must not join normal and sensitive data.
            if action == "MERGE" and not old.is_pinned and old_sensitive != op_sensitive:
                return (
                    self._rejected(
                        index,
                        action,
                        "REJECTED_PRIVACY_MIX_MERGE",
                        operation.target_id,
                    ),
                    False,
                )

        try:
            entity_ids: list[str] = []
            if action != "IGNORE" and operation.entities:
                references = self.db.list_entities_in_vault(vault_id, limit=30)
                entity_ids = self._resolve_entity_ids(vault_id, operation.entities, references)

            if action == "ADD":
                content = operation.content.strip() or user_text.strip()
                if not content:
                    return self._rejected(index, action, "REJECTED_EMPTY_CONTENT", None), False
                item = self.sdk.add(
                    content=content,
                    vault_id=vault_id,
                    memory_type=operation.memory_type,
                    privacy_level=operation.privacy_level,
                    context_scope=operation.context_scope,
                    confidence=operation.confidence,
                    ttl_hours=effective_ttl,
                    entity_ids=entity_ids,
                    source_session=session_id,
                    source_msg_id=source_msg_id,
                    raw_excerpt=conversation,
                    write_reason=f"ingest:ADD:{operation.reason or 'llm'}",
                )
                if prefilter.correction_hint and item.memory_type == MemoryType.PROCEDURAL:
                    self.db.record_memory_mention([item.memory_id], weight=1.0)
                link_targets, link_rejections = self._apply_links(item.memory_id, operation.links, vault_id)
                return (
                    OperationOutcome(
                        index=index,
                        action=action,
                        status="executed",
                        reason="ADDED",
                        memory_id=item.memory_id,
                        link_targets=link_targets,
                        link_rejections=link_rejections,
                    ),
                    False,
                )

            if action == "UPDATE":
                assert old is not None and operation.target_id is not None
                content = operation.content.strip() or user_text.strip()
                if not content:
                    return self._rejected(index, action, "REJECTED_EMPTY_CONTENT", operation.target_id), False
                item = self.sdk.supersede(
                    old.memory_id,
                    new_content=content,
                    confidence=operation.confidence,
                    ttl_hours=effective_ttl,
                    context_scope=effective_context_scope,
                    entity_ids=entity_ids,
                    force_pinned=False,
                    raw_excerpt=conversation,
                    privacy_level=operation.privacy_level,
                )
                # Preserve the turn provenance on the returned new/conflict row too.
                if session_id or source_msg_id:
                    self.db.update_memory_in_place(
                        item.memory_id,
                        source_session=session_id,
                        source_msg_id=source_msg_id,
                        raw_excerpt=item.raw_excerpt or conversation,
                    )

                outcome_status: Literal["executed", "downgraded"] = "executed"
                reason = "UPDATED"
                if item.write_reason == "guard_short_term_no_overwrite_long_term":
                    outcome_status = "downgraded"
                    reason = "GUARD_SHORT_TERM_NO_OVERWRITE_LONG_TERM"
                elif item.status == MemoryStatus.CONFLICT_PENDING:
                    outcome_status = "downgraded"
                    reason = "GUARD_CONFLICT_PENDING"
                link_targets, link_rejections = self._apply_links(item.memory_id, operation.links, vault_id)
                return (
                    OperationOutcome(
                        index=index,
                        action=action,
                        status=outcome_status,
                        reason=reason,
                        memory_id=item.memory_id,
                        link_targets=link_targets,
                        link_rejections=link_rejections,
                    ),
                    False,
                )

            if action == "MERGE":
                assert old is not None and operation.target_id is not None
                merge_content = operation.content.strip() or old.content
                incoming_content = operation.content.strip() or user_text.strip() or old.content
                inherited_context_scope = (
                    effective_context_scope
                    if effective_context_scope is not None
                    else old.context_scope
                )

                # Guard 1 (aligned with sdk.supersede): Short-lived detail must
                # never contaminate a durable target (even if pinned); downgrade
                # straight to a TTL episodic ADD without creating conflict noise.
                if short_term_attempt and old.ttl_expires_at is None:
                    short_content = operation.content.strip() or user_text.strip()
                    if not short_content:
                        return self._rejected(
                            index, action, "REJECTED_EMPTY_CONTENT", operation.target_id
                        ), False
                    short_ttl = effective_ttl if effective_ttl is not None else 24.0
                    short_item = self.sdk.add(
                        content=short_content,
                        vault_id=vault_id,
                        memory_type=MemoryType.EPISODIC,
                        privacy_level=(
                            PrivacyLevel.SENSITIVE
                            if old_sensitive or op_sensitive
                            else old.privacy_level
                        ),
                        context_scope=inherited_context_scope,
                        confidence=operation.confidence,
                        ttl_hours=short_ttl,
                        entity_ids=entity_ids,
                        source_session=session_id,
                        source_msg_id=source_msg_id,
                        raw_excerpt=conversation,
                        write_reason="guard_short_term_no_overwrite_long_term",
                    )
                    link_targets, link_rejections = self._apply_links(
                        short_item.memory_id, operation.links, vault_id
                    )
                    return (
                        OperationOutcome(
                            index=index,
                            action=action,
                            status="downgraded",
                            reason="GUARD_SHORT_TERM_NO_OVERWRITE_LONG_TERM",
                            memory_id=short_item.memory_id,
                            link_targets=link_targets,
                            link_rejections=link_rejections,
                        ),
                        False,
                    )

                # Guard 2: A pinned redline is an absolute no-touch boundary.
                # Append the challenger as conflict_pending instead of mutating.
                if old.is_pinned:
                    conflict_item = self.sdk.add(
                        content=incoming_content,
                        vault_id=vault_id,
                        memory_type=old.memory_type,
                        privacy_level=(
                            PrivacyLevel.SENSITIVE
                            if old_sensitive or op_sensitive
                            else old.privacy_level
                        ),
                        context_scope=inherited_context_scope,
                        confidence=operation.confidence,
                        ttl_hours=effective_ttl,
                        entity_ids=entity_ids,
                        status=MemoryStatus.CONFLICT_PENDING,
                        source_session=session_id,
                        source_msg_id=source_msg_id,
                        raw_excerpt=conversation,
                        write_reason="guard_conflict_pending_review",
                    )
                    self.sdk.link(
                        conflict_item.memory_id,
                        old.memory_id,
                        relation_type="contradicts",
                        strength=0.95,
                    )
                    link_targets, link_rejections = self._apply_links(
                        conflict_item.memory_id, operation.links, vault_id
                    )
                    return (
                        OperationOutcome(
                            index=index,
                            action=action,
                            status="downgraded",
                            reason="GUARD_CONFLICT_PENDING",
                            memory_id=conflict_item.memory_id,
                            link_targets=link_targets,
                            link_rejections=link_rejections,
                        ),
                        False,
                    )

                merged_raw = _append_bounded_merge_excerpt(old.raw_excerpt, conversation)
                merged_source_msg = _append_unique_source_msg_id(old.source_msg_id, source_msg_id)
                merge_now = utc_now_iso()
                updated = self.db.update_memory_in_place(
                    old.memory_id,
                    content=merge_content,
                    context_scope=effective_context_scope,
                    raw_excerpt=merged_raw,
                    source_msg_id=merged_source_msg,
                    last_validated_at=merge_now,
                    updated_at=merge_now,
                    entity_ids=entity_ids,
                )
                if updated is None:
                    return self._rejected(index, action, "REJECTED_TARGET_NOT_FOUND", old.memory_id), False
                self.db.record_memory_mention([updated.memory_id], weight=1.2)
                if self.sdk.embedder is not None and self.sdk.vector_index is not None:
                    vector = self.sdk.embedder.embed(
                        [f"{updated.content} {updated.context_scope}".strip()]
                    )[0]
                    self.sdk.vector_index.upsert(updated.memory_id, vector)
                link_targets, link_rejections = self._apply_links(updated.memory_id, operation.links, vault_id)
                return (
                    OperationOutcome(
                        index=index,
                        action=action,
                        status="executed",
                        reason="MERGED",
                        memory_id=updated.memory_id,
                        link_targets=link_targets,
                        link_rejections=link_rejections,
                    ),
                    False,
                )

            # IGNORE: optional same-vault freshness reinforcement, never a write.
            target_id = operation.target_id
            target = self.db.get_memory(target_id) if target_id else None
            if (
                target is not None
                and target.vault_id == vault_id
                and target.status == MemoryStatus.ACTIVE
                and target.valid_to is None
            ):
                self.db.mark_memory_validated(target.memory_id)
                self.db.record_memory_mention([target.memory_id], weight=1.0)
                return (
                    OperationOutcome(
                        index=index,
                        action=action,
                        status="ignored",
                        reason="IGNORED_AND_VALIDATED",
                        memory_id=target.memory_id,
                    ),
                    False,
                )
            return (
                OperationOutcome(
                    index=index,
                    action=action,
                    status="ignored",
                    reason="IGNORED_NO_TARGET",
                    memory_id=target_id,
                ),
                False,
            )
        except Exception as exc:
            return (
                OperationOutcome(
                    index=index,
                    action=action,
                    status="rejected",
                    reason="EXECUTION_ERROR",
                    memory_id=operation.target_id,
                    error=f"{type(exc).__name__}: {exc}",
                ),
                True,
            )

    @staticmethod
    def _rejected(
        index: int,
        action: str,
        reason: str,
        memory_id: str | None,
    ) -> OperationOutcome:
        return OperationOutcome(
            index=index,
            action=action,
            status="rejected",
            reason=reason,
            memory_id=memory_id,
        )

    def _apply_links(
        self,
        source_id: str,
        links: list[LinkDraft],
        vault_id: str,
    ) -> tuple[list[str], list[str]]:
        targets: list[str] = []
        rejected: list[str] = []
        source = self.db.get_memory(source_id)
        for link in links:
            target_id = (link.target_memory_id or "").strip()
            if not target_id:
                rejected.append("LINK_TARGET_EMPTY")
                continue
            if target_id == source_id:
                rejected.append("LINK_SELF_TARGET")
                continue
            target = self.db.get_memory(target_id)
            if target is None:
                rejected.append(f"LINK_TARGET_NOT_FOUND:{target_id}")
                continue
            if target.vault_id not in {vault_id, "shared"}:
                rejected.append(f"LINK_CROSS_VAULT:{target_id}")
                continue
            if target.status not in {MemoryStatus.ACTIVE, MemoryStatus.CONFLICT_PENDING}:
                rejected.append(f"LINK_TARGET_INACTIVE:{target_id}")
                continue
            if (
                source is not None
                and target.vault_id != source.vault_id
                and (
                    target.privacy_level == PrivacyLevel.SENSITIVE
                    or source.privacy_level == PrivacyLevel.SENSITIVE
                )
            ):
                rejected.append(f"LINK_PRIVACY_BLOCK:{target_id}")
                continue
            self.sdk.link(
                source_id,
                target_id,
                relation_type=(link.relation_type or "related_to").strip() or "related_to",
                strength=link.strength,
            )
            targets.append(target_id)
        return targets, rejected


__all__ = [
    "ChatJSONLLM",
    "ConsolidationEngine",
    "EntityDraft",
    "IngestOperation",
    "IngestPlan",
    "IngestResult",
    "LinkDraft",
    "OperationOutcome",
    "PrefilterResult",
    "gather_conflict_candidates",
    "prefilter_turn",
]
