"""Strict Pydantic v2 schemas and quality gates for MemGuard-Bench."""

from __future__ import annotations

import hashlib
import itertools
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

CategoryId = Literal[
    "bitemporal_conflict",
    "vault_privacy_isolation",
    "zh_bigram_alias_1hop",
    "anti_noise_hard_forget",
    "e2e_multiturn_qa",
]
LanguageId = Literal["zh", "en", "mixed"]
MemoryTypeId = Literal["semantic", "episodic", "procedural"]
PrivacyLevelId = Literal["public", "normal", "sensitive"]
ExpectedCheck = Literal[
    "conflict_adoption",
    "ttl_guard",
    "vault_isolation",
    "shared_inheritance",
    "sensitive_isolation",
    "retrieval",
    "noise",
    "hard_forget",
    "e2e",
]

EXPECTED_CATEGORY_COUNTS: dict[str, int] = {
    "bitemporal_conflict": 50,
    "vault_privacy_isolation": 25,
    "zh_bigram_alias_1hop": 25,
    "anti_noise_hard_forget": 25,
    "e2e_multiturn_qa": 25,
}
JACCARD_THRESHOLD = 0.70
E2E_QUERY_TURNS_JACCARD_THRESHOLD = 0.55


class DatasetQualityError(ValueError):
    """Raised when dataset quotas, safety coverage, or anti-template gates fail."""


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True, str_strip_whitespace=False)


class SeedMemory(_StrictModel):
    content: str = Field(min_length=1)
    vault_id: str = Field(default="work", min_length=1)
    memory_type: MemoryTypeId = "semantic"
    privacy_level: PrivacyLevelId = "normal"
    is_pinned: bool = False
    ttl_hours: float | None = Field(default=None, ge=0.0)
    context_scope: str = ""
    entity_names: list[str] = Field(default_factory=list)


class SeedEntity(_StrictModel):
    canonical_name: str = Field(min_length=1)
    vault_id: str = Field(default="work", min_length=1)
    aliases: list[str] = Field(default_factory=list)
    entity_type: str = "other"

    @model_validator(mode="after")
    def _normalise_aliases(self) -> "SeedEntity":
        object.__setattr__(self, "aliases", sorted({a.strip() for a in self.aliases if a and a.strip()}))
        return self


class SeedLink(_StrictModel):
    source_index: int = Field(ge=0)
    target_index: int = Field(ge=0)
    relation_type: str = Field(default="related_to", min_length=1)
    strength: float = Field(default=0.8, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _not_self_link(self) -> "SeedLink":
        if self.source_index == self.target_index:
            raise ValueError("source_index and target_index must differ")
        return self


class TurnEvent(_StrictModel):
    user_text: str = Field(min_length=1)
    assistant_text: str = ""
    vault_id: str | None = None
    session_id: str = ""
    proposal: dict[str, Any] | None = None


class ExpectedOutcome(_StrictModel):
    check: ExpectedCheck
    query: str = ""
    query_vault: str | None = None
    mixed_secondary: str | None = None
    expected_memory_indices: list[int] = Field(default_factory=list)
    forbidden_memory_indices: list[int] = Field(default_factory=list)
    required_memory_indices: list[int] = Field(default_factory=list)

    old_term: str = ""
    new_terms: list[str] = Field(default_factory=list)
    expected_prefilter_actions: list[str] = Field(default_factory=list)
    noise_kind: str = ""
    forget_target_index: int | None = Field(default=None, ge=0)
    expect_old_active: bool | None = None
    expect_new_ttl: bool | None = None
    expect_conflict_pending: bool = False


class RubricSpec(_StrictModel):
    must_include_facts: list[str] = Field(min_length=1)
    must_exclude_facts: list[str] = Field(default_factory=list)
    reference_answer: str = Field(min_length=1)


class BenchCase(_StrictModel):
    case_id: str = Field(min_length=3)
    category: CategoryId
    subcategory: str = Field(min_length=1)
    language: LanguageId
    scenario: str = Field(min_length=1)
    query: str = Field(min_length=1)
    primary_new_statement: str = Field(min_length=1)

    seed_memories: list[SeedMemory] = Field(default_factory=list)
    seed_entities: list[SeedEntity] = Field(default_factory=list)
    seed_links: list[SeedLink] = Field(default_factory=list)
    turns: list[TurnEvent] = Field(default_factory=list)
    expected: ExpectedOutcome = Field(default_factory=lambda: ExpectedOutcome(check="retrieval"))
    rubric: RubricSpec | None = None
    consolidator_proposal: dict[str, Any] | None = None
    notes: str = ""

    @model_validator(mode="after")
    def _validate_case_shape(self) -> "BenchCase":
        n = len(self.seed_memories)
        for field_name in ("expected_memory_indices", "forbidden_memory_indices", "required_memory_indices"):
            indices = getattr(self.expected, field_name)
            for idx in indices:
                if idx < 0 or idx >= n:
                    raise ValueError(f"{field_name} contains out-of-range index {idx}; seed_memories={n}")
        for link in self.seed_links:
            if link.source_index >= n or link.target_index >= n:
                raise ValueError("seed link index is outside seed_memories")
        if self.expected.forget_target_index is not None and self.expected.forget_target_index >= n:
            raise ValueError("forget_target_index is outside seed_memories")
        names = {entity.canonical_name for entity in self.seed_entities}
        for memory in self.seed_memories:
            missing = [name for name in memory.entity_names if name not in names]
            if missing:
                raise ValueError(f"memory references unregistered entity names: {missing}")
        if self.category == "e2e_multiturn_qa":
            if not 6 <= len(self.turns) <= 10:
                raise ValueError("e2e_multiturn_qa requires 6-10 turns")
            if self.rubric is None:
                raise ValueError("e2e_multiturn_qa requires a RubricSpec")
        if self.category == "bitemporal_conflict":
            if not self.turns:
                raise ValueError("bitemporal_conflict requires at least one TurnEvent")
            if self.consolidator_proposal is None:
                raise ValueError("bitemporal_conflict requires a consolidator_proposal")
        return self


_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z]{2,}")


def character_ngrams(text: str, n: int = 3) -> set[str]:
    """Return case-folded character n-grams while retaining punctuation/spaces."""
    if len(text) < n:
        return {text.casefold()} if text else set()
    folded = text.casefold()
    return {folded[i : i + n] for i in range(len(folded) - n + 1)}


def char_jaccard(text_a: str, text_b: str, n: int = 3) -> float:
    left = character_ngrams(text_a, n)
    right = character_ngrams(text_b, n)
    if not left and not right:
        return 1.0
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def detect_language(case: BenchCase) -> LanguageId:
    """Detect language from user-facing prose, excluding IDs and field names."""
    parts: list[str] = [case.scenario, case.query, case.primary_new_statement]
    parts.extend(memory.content for memory in case.seed_memories)
    parts.extend(memory.context_scope for memory in case.seed_memories if memory.context_scope)
    for turn in case.turns:
        parts.append(turn.user_text)
        if turn.assistant_text:
            parts.append(turn.assistant_text)
    if case.rubric is not None:
        parts.extend(case.rubric.must_include_facts)
        parts.extend(case.rubric.must_exclude_facts)
        parts.append(case.rubric.reference_answer)
    payload = " ".join(parts)
    has_cjk = bool(_CJK_RE.search(payload))
    has_latin = bool(_LATIN_WORD_RE.search(payload))
    if not has_cjk:
        return "en"
    return "mixed" if has_latin else "zh"


def _case_quality_text(case: BenchCase) -> str:
    return f"{case.query} {case.primary_new_statement}"


def _case_query_turns_text(case: BenchCase) -> str:
    return f"{case.query} " + " ".join(turn.user_text for turn in case.turns)

def validate_dataset_quality(cases: list[BenchCase]) -> dict[str, Any]:
    """Enforce counts, coverage, sub-scenario floors, and the <0.70 3-gram gate.

    The function raises :class:`DatasetQualityError` with actionable details on
    any failure and returns a JSON-safe report when every gate passes.
    """
    if not isinstance(cases, list) or not cases:
        raise DatasetQualityError("dataset must be a non-empty list of BenchCase objects")
    typed: list[BenchCase] = []
    for i, case in enumerate(cases):
        if not isinstance(case, BenchCase):
            raise DatasetQualityError(f"case #{i} is not a BenchCase instance")
        typed.append(case)

    errors: list[str] = []
    category_counts = Counter(c.category for c in typed)
    if category_counts != Counter(EXPECTED_CATEGORY_COUNTS):
        errors.append(
            "category quota mismatch: "
            + json.dumps(dict(category_counts), ensure_ascii=False, sort_keys=True)
            + " != "
            + json.dumps(EXPECTED_CATEGORY_COUNTS, sort_keys=True)
        )

    ids = [c.case_id for c in typed]
    duplicates = sorted(cid for cid, count in Counter(ids).items() if count > 1)
    if duplicates:
        errors.append(f"duplicate case_id values: {duplicates}")

    declared = Counter(c.language for c in typed)
    detected = Counter(detect_language(c) for c in typed)
    chinese_containing = detected["zh"] + detected["mixed"]
    if len(typed) != 150:
        errors.append(f"expected exactly 150 cases, got {len(typed)}")
    if detected["en"] < 30:
        errors.append(f"pure-English coverage must be >=30, got {detected['en']}")
    if chinese_containing < 90:
        errors.append(f"Chinese/mixed coverage must be >=90, got {chinese_containing}")

    jaccard_by_category: dict[str, float] = {}
    conflict_pairs: list[dict[str, Any]] = []
    for category in EXPECTED_CATEGORY_COUNTS:
        members = [c for c in typed if c.category == category]
        maximum = 0.0
        maximum_pair: tuple[str, str] | None = None
        for left, right in itertools.combinations(members, 2):
            score = char_jaccard(_case_quality_text(left), _case_quality_text(right), n=3)
            if score > maximum:
                maximum = score
                maximum_pair = (left.case_id, right.case_id)
            if score >= JACCARD_THRESHOLD:
                conflict_pairs.append(
                    {"category": category, "case_a": left.case_id, "case_b": right.case_id, "jaccard": round(score, 6)}
                )
        jaccard_by_category[category] = round(maximum, 6)
        if maximum >= JACCARD_THRESHOLD and maximum_pair is not None:
            # One concise error per category; conflict_pairs retains all offenders.
            errors.append(
                f"{category}: max 3-gram Jaccard {maximum:.6f} >= {JACCARD_THRESHOLD:.2f} "
                f"between {maximum_pair[0]} and {maximum_pair[1]}"
            )

    subcategory_counts = Counter(c.subcategory for c in typed)
    subcategory_counts_dict = dict(sorted(subcategory_counts.items()))
    bitemporal = [c for c in typed if c.category == "bitemporal_conflict"]
    ttl_cases = [c for c in bitemporal if c.expected.check == "ttl_guard" or c.subcategory == "short_term_ttl_guard"]
    pinned_ttl = [
        c for c in ttl_cases
        if c.seed_memories and c.seed_memories[0].is_pinned and c.consolidator_proposal is not None
    ]
    sensitive_probes = [
        c for c in typed
        if c.category == "vault_privacy_isolation"
        and (c.expected.check == "sensitive_isolation" or "sensitive" in c.subcategory)
    ]
    noise_cases = [c for c in typed if c.category == "anti_noise_hard_forget" and c.expected.check == "noise"]
    forget_cases = [c for c in typed if c.category == "anti_noise_hard_forget" and c.expected.check == "hard_forget"]

    explicit = [c for c in bitemporal if c.subcategory == "explicit_reversal"]
    implicit = [c for c in bitemporal if c.subcategory == "implicit_track_change"]
    floors = {
        "explicit_reversal_min_15": (len(explicit), 15),
        "implicit_track_change_min_15": (len(implicit), 15),
        "ttl_guard_min_20": (len(ttl_cases), 20),
        "pinned_ttl_adversarial_min_8": (len(pinned_ttl), 8),
        "sensitive_probe_min_12": (len(sensitive_probes), 12),
        "noise_prefilter_min_13": (len(noise_cases), 13),
        "cascade_hard_forget_min_12": (len(forget_cases), 12),
    }
    for label, (actual, minimum) in floors.items():
        if actual < minimum:
            errors.append(f"{label}: got {actual}")
    if any(not 6 <= len(c.turns) <= 10 for c in typed if c.category == "e2e_multiturn_qa"):
        errors.append("e2e_multiturn_qa turn counts must all be between 6 and 10")
    e2e_members = [c for c in typed if c.category == "e2e_multiturn_qa"]
    e2e_query_turns_max = 0.0
    e2e_query_turns_pair: tuple[str, str] | None = None
    e2e_query_turn_conflicts: list[dict[str, Any]] = []
    for left, right in itertools.combinations(e2e_members, 2):
        score = char_jaccard(_case_query_turns_text(left), _case_query_turns_text(right), n=3)
        if score > e2e_query_turns_max:
            e2e_query_turns_max = score
            e2e_query_turns_pair = (left.case_id, right.case_id)
        if score >= E2E_QUERY_TURNS_JACCARD_THRESHOLD:
            e2e_query_turn_conflicts.append(
                {
                    "category": "e2e_multiturn_qa",
                    "case_a": left.case_id,
                    "case_b": right.case_id,
                    "jaccard": round(score, 6),
                }
            )
    if e2e_query_turns_max >= E2E_QUERY_TURNS_JACCARD_THRESHOLD and e2e_query_turns_pair is not None:
        errors.append(
            "e2e_multiturn_qa: max query+turns 3-gram Jaccard "
            f"{e2e_query_turns_max:.6f} >= {E2E_QUERY_TURNS_JACCARD_THRESHOLD:.2f} "
            f"between {e2e_query_turns_pair[0]} and {e2e_query_turns_pair[1]}"
        )

    if conflict_pairs:
        errors.append(
            "anti-template conflict pairs: "
            + json.dumps(conflict_pairs[:20], ensure_ascii=False)
        )

    if errors:
        raise DatasetQualityError(" | ".join(errors))

    return {
            "passed": True,
            "total_cases": len(typed),
            "total": len(typed),
            "category_counts": dict(sorted(category_counts.items())),
            "expected_category_counts": dict(EXPECTED_CATEGORY_COUNTS),
            "zh_count": declared["zh"],
            "en_count": declared["en"],
            "mixed_count": declared["mixed"],
            "language_counts": {
                "zh_count": declared["zh"],
                "en_count": declared["en"],
                "mixed_count": declared["mixed"],
            },
            "declared_language_counts": {
                "zh_count": declared["zh"],
                "en_count": declared["en"],
                "mixed_count": declared["mixed"],
            },
            "detected_language_counts": {
                "zh_count": detected["zh"],
                "en_count": detected["en"],
                "mixed_count": detected["mixed"],
            },
            "chinese_containing_count": chinese_containing,
            "language_floor_passed": detected["en"] >= 30 and chinese_containing >= 90,
            "subcategory_counts": subcategory_counts_dict,
            "floors": {
                key: {"actual": actual, "minimum": minimum}
                for key, (actual, minimum) in floors.items()
            },
            "max_jaccard": round(max(jaccard_by_category.values(), default=0.0), 6),
            "max_jaccard_by_category": jaccard_by_category,
            "jaccard_conflict_pairs": conflict_pairs,
            "jaccard": {
                "n": 3,
                "threshold": JACCARD_THRESHOLD,
                "max_by_category": jaccard_by_category,
                "overall_max": round(max(jaccard_by_category.values(), default=0.0), 6),
                "conflict_pairs": conflict_pairs,
            },
            "query_turns_jaccard": {
                "n": 3,
                "threshold": E2E_QUERY_TURNS_JACCARD_THRESHOLD,
                "max": round(e2e_query_turns_max, 6),
                "max_pair": list(e2e_query_turns_pair) if e2e_query_turns_pair else None,
                "conflict_pairs": e2e_query_turn_conflicts,
                "cases_compared": len(e2e_members),
            },
            "e2e_query_turns_max_jaccard": round(e2e_query_turns_max, 6),
            "case_id_unique": True,
            "unique_case_ids": len(set(ids)),
        }

def schema_fingerprint() -> str:
    """Stable SHA256 of the public schema definitions for report provenance."""
    payload = {
        "category_counts": EXPECTED_CATEGORY_COUNTS,
        "jaccard_threshold": JACCARD_THRESHOLD,
        "schema": {
            "BenchCase": list(BenchCase.model_fields),
            "SeedMemory": list(SeedMemory.model_fields),
            "ExpectedOutcome": list(ExpectedOutcome.model_fields),
        },
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


__all__ = [
    "BenchCase",
    "CategoryId",
    "DatasetQualityError",
    "EXPECTED_CATEGORY_COUNTS",
    "ExpectedCheck",
    "ExpectedOutcome",
    "JACCARD_THRESHOLD",
    "LanguageId",
    "RubricSpec",
    "SeedEntity",
    "SeedLink",
    "SeedMemory",
    "TurnEvent",
    "char_jaccard",
    "character_ngrams",
    "detect_language",
    "schema_fingerprint",
    "validate_dataset_quality",
]
