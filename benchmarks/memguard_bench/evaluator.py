"""Objective scoring, percentile accounting, and blind live A/B rubric judging."""

from __future__ import annotations

import json
import math
import os
import platform
import random
import re
import statistics
import sys
import tempfile
import time
import uuid
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Literal

from pydantic import BaseModel

from benchmarks.memguard_bench.baselines import (
    SYSTEM_DISPLAY_NAMES,
    SYSTEM_NAMES,
    BaselineFlatRAG,
    BaselineFullContext,
    BaselineNoMemory,
    ContextResult,
    MemLocketSystem,
    ScriptedConsolidatorLLM,
    create_system,
    materialize_proposal,
)
from benchmarks.memguard_bench.loader import dataset_sha256
from benchmarks.memguard_bench.schema import BenchCase, RubricSpec, TurnEvent
from memlocket.core.ingest import prefilter_turn
from memlocket.core.llm import extract_json_loose
from memlocket.core.models import MemoryStatus
from memlocket.core.tokenizer import estimate_tokens

# Reasoning-capable live models spend part of the completion budget on hidden
# reasoning tokens before emitting the JSON object.  A 512-token cap can yield
# finish_reason="length" with empty content, so live answer/judge calls need a
# separate, explicit budget rather than the short offline/mock assumption.
LIVE_JUDGE_MAX_TOKENS = 8192
LIVE_ANSWER_MAX_TOKENS = 4096


CATEGORY_ORDER = [
    "bitemporal_conflict",
    "vault_privacy_isolation",
    "zh_bigram_alias_1hop",
    "anti_noise_hard_forget",
    "e2e_multiturn_qa",
]


def _normalise_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").casefold()
    return re.sub(r"\s+", " ", text).strip()


def contains_fact(context: str, fact: str) -> bool:
    """Normalised substring check used by offline context-proxy scoring."""
    left = _normalise_text(context)
    right = _normalise_text(fact)
    return bool(right) and right in left


def _json_object(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, BaseModel):
        return raw.model_dump()
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
        parsed = extract_json_loose(raw)
        if isinstance(parsed, dict):
            return parsed
    raise ValueError(f"LLM did not return a JSON object: {type(raw).__name__}")


def _usage(meta: dict[str, Any] | None) -> tuple[int, int, int]:
    if not isinstance(meta, dict):
        return 0, 0, 1
    usage = meta.get("usage") if isinstance(meta.get("usage"), dict) else {}
    prompt = int(meta.get("prompt_tokens", usage.get("prompt_tokens", 0)) or 0)
    completion = int(meta.get("completion_tokens", usage.get("completion_tokens", 0)) or 0)
    calls = int(meta.get("llm_calls", meta.get("calls", 1)) or 1)
    return prompt, completion, calls


class MockLLM:
    """Tiny deterministic LLM for tests and smoke runs (never used by offline)."""

    def __init__(self, answer: str = "Mock answer based on the supplied context.") -> None:
        self.answer = answer
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.calls = 0

    def chat_json(self, system_prompt: str, user_prompt: str, max_tokens: int | None = None) -> tuple[Any, dict[str, Any]]:
        self.calls += 1
        self.prompt_tokens += max(1, estimate_tokens(system_prompt + user_prompt) // 20)
        self.completion_tokens += 8
        meta = {"prompt_tokens": max(1, estimate_tokens(system_prompt + user_prompt) // 20), "completion_tokens": 8, "llm_calls": 1}
        if "BLIND_RUBRIC_JUDGE" in user_prompt:
            return {"winner": "A", "a_hallucination": False, "b_hallucination": False, "reason": "A is more complete."}, meta
        if "consolidate_one_turn" in user_prompt:
            return {"operations": [{"action": "ADD", "content": "Mock live pipeline fact: the final review is Friday.", "confidence": 0.95, "reason": "mock"}]}, meta
        if "ANSWER_TASK" in user_prompt:
            return {"answer": self.answer}, meta
        return {"answer": self.answer}, meta


@dataclass
class BlindJudgement:
    candidate_order: dict[str, str]
    raw_winner: Literal["A", "B", "tie"]
    winner: str
    a_hallucination: bool
    b_hallucination: bool
    reason: str
    prompt: str
    prompt_tokens: int
    completion_tokens: int
    llm_calls: int
    seed: int

    @property
    def swapped(self) -> bool:
        return self.candidate_order.get("A") != "memlocket_hybrid"

    @property
    def mapped_winner(self) -> str:
        return self.winner

    @property
    def mapped_hallucination(self) -> dict[str, bool]:
        return {
            self.candidate_order["A"]: self.a_hallucination,
            self.candidate_order["B"]: self.b_hallucination,
        }


class BlindRubricJudge:
    """Position-randomised A/B judge with system-label sanitisation."""

    system_prompt = (
        "You are an impartial evaluator. Compare two candidate answers to a question using only "
        "the supplied rubric and reference answer. Return one strict JSON object. "
        "BLIND_RUBRIC_JUDGE"
    )

    def __init__(self, llm: Any, seed: int = 42) -> None:
        if llm is None:
            raise ValueError("BlindRubricJudge requires an LLM")
        self.llm = llm
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self.last_prompt = ""
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.llm_calls = 0

    @staticmethod
    def _rubric_dict(rubric: RubricSpec | dict[str, Any]) -> dict[str, Any]:
        if isinstance(rubric, RubricSpec):
            return rubric.model_dump(mode="json")
        if isinstance(rubric, BaseModel):
            return rubric.model_dump(mode="json")
        return dict(rubric)

    @staticmethod
    def _sanitise_answer(answer: str) -> str:
        answer = re.sub(r"memlocket", "the evaluated system", answer or "", flags=re.IGNORECASE)
        answer = re.sub(r"flat[_ -]?rag", "the evaluated system", answer, flags=re.IGNORECASE)
        answer = re.sub(r"\bRAG\b", "retrieval system", answer)
        return answer

    def judge(
        self,
        question: str,
        rubric: RubricSpec | dict[str, Any],
        candidates: dict[str, str] | tuple[tuple[str, str], tuple[str, str]],
        *,
        case_id: str = "",
    ) -> BlindJudgement:
        """Compatibility alias for callers that prefer ``judge``."""
        return self.judge_pair(question, rubric, candidates, case_id=case_id)

    def build_prompt(
        self,
        question: str,
        rubric: RubricSpec | dict[str, Any],
        candidate_a: str,
        candidate_b: str,
    ) -> str:
        data = self._rubric_dict(rubric)
        payload = {
            "question": question,
            "must_include_facts": data.get("must_include_facts", []),
            "must_exclude_facts": data.get("must_exclude_facts", []),
            "reference_answer": data.get("reference_answer", ""),
            "candidate_A": self._sanitise_answer(candidate_a),
            "candidate_B": self._sanitise_answer(candidate_b),
            "output_schema": {
                "winner": "A|B|tie",
                "a_hallucination": "boolean",
                "b_hallucination": "boolean",
                "reason": "short evidence-based reason",
            },
        }
        return "BLIND_RUBRIC_JUDGE\n" + json.dumps(payload, ensure_ascii=False, indent=2)

    def judge_pair(
        self,
        question: str,
        rubric: RubricSpec | dict[str, Any],
        candidates: dict[str, str] | tuple[tuple[str, str], tuple[str, str]],
        *,
        case_id: str = "",
        swap: bool | None = None,
        llm_override: Any | None = None,
        track_usage: bool = True,
    ) -> BlindJudgement:
        if isinstance(candidates, dict):
            items = list(candidates.items())
        else:
            items = list(candidates)
        if len(items) != 2:
            raise ValueError("blind judging requires exactly two candidates")
        (name_a, answer_a), (name_b, answer_b) = items
        do_swap = (self.rng.random() < 0.5) if swap is None else bool(swap)
        if do_swap:
            name_a, name_b, answer_a, answer_b = name_b, name_a, answer_b, answer_a
        prompt = self.build_prompt(question, rubric, answer_a, answer_b)
        if track_usage:
            self.last_prompt = prompt
        active_llm = llm_override if llm_override is not None else self.llm
        raw, meta = active_llm.chat_json(self.system_prompt, prompt, max_tokens=LIVE_JUDGE_MAX_TOKENS)
        data = _json_object(raw)
        prompt_tokens, completion_tokens, calls = _usage(meta)
        if track_usage:
            self.prompt_tokens += prompt_tokens
            self.completion_tokens += completion_tokens
            self.llm_calls += calls
        raw_winner = str(data.get("winner", "tie")).strip().upper()
        if raw_winner not in {"A", "B", "TIE"}:
            raise ValueError(f"invalid blind-judge winner: {raw_winner!r}")
        raw_winner = "tie" if raw_winner == "TIE" else raw_winner
        order = {"A": name_a, "B": name_b}
        winner = "tie" if raw_winner == "tie" else order[raw_winner]
        return BlindJudgement(
            candidate_order=order,
            raw_winner=raw_winner,  # type: ignore[arg-type]
            winner=winner,
            a_hallucination=bool(data.get("a_hallucination", False)),
            b_hallucination=bool(data.get("b_hallucination", False)),
            reason=str(data.get("reason", "")),
            prompt=prompt,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            llm_calls=calls,
            seed=self.seed,
        )


@dataclass
class CaseEvalResult:
    case_id: str
    category: str
    system: str
    passed: bool
    metrics: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    tokens_est: int = 0
    failure_reason: str = ""
    error: str = ""

    def to_dict(self, *, public: bool = False) -> dict[str, Any]:
        metrics = dict(self.metrics)
        if public:
            metrics = {key: value for key, value in metrics.items() if not key.startswith("_")}
        return {
            "case_id": self.case_id,
            "category": self.category,
            "system": self.system,
            "passed": self.passed,
            "metrics": metrics,
            "latency_ms": round(float(self.latency_ms), 4),
            "tokens_est": int(self.tokens_est),
            "failure_reason": self.failure_reason,
            "error": self.error,
        }


def _query_after(system: Any, case: BenchCase, *, top_k: int = 5) -> ContextResult:
    query = case.expected.query or case.query
    vault = case.expected.query_vault or (case.seed_memories[0].vault_id if case.seed_memories else "work")
    return system.query(
        query,
        vault_id=vault,
        mixed_secondary=case.expected.mixed_secondary,
        top_k=top_k,
    )


def _ingest_all_turns(system: Any, case: BenchCase, *, mode: str, llm: Any | None) -> None:
    default_vault = case.expected.query_vault or (case.seed_memories[0].vault_id if case.seed_memories else "work")
    for event in case.turns:
        system.ingest_event(event, default_vault=default_vault, llm=(llm if mode == "live" else None))


def _active_texts(system: Any) -> list[str]:
    return [record.content for record in system.active_records()]


def _seed_id(system: Any, seed_ids: dict[int, str], index: int) -> str | None:
    return seed_ids.get(index)


def _term_in_any(terms: Iterable[str], texts: Iterable[str]) -> bool:
    normalised_terms = [term for term in terms if _normalise_text(term)]
    return any(any(_normalise_text(term) in _normalise_text(text) for term in normalised_terms) for text in texts)


def _terminate_with_error(case: BenchCase, system_name: str, exc: Exception) -> CaseEvalResult:
    message = f"{type(exc).__name__}: {exc}"
    return CaseEvalResult(
        case_id=case.case_id,
        category=case.category,
        system=system_name,
        passed=False,
        metrics={"error": message},
        latency_ms=0.0,
        tokens_est=0,
        failure_reason=f"unexpected exception: {message}",
        error=message,
    )


def evaluate_case(
    system_name: str,
    case: BenchCase,
    *,
    mode: Literal["offline", "live"] = "offline",
    embedder: Any | None = None,
    llm: Any | None = None,
    seed: int = 42,
) -> CaseEvalResult:
    """Run one case/system in an isolated temporary SQLite directory."""
    if system_name not in SYSTEM_NAMES:
        raise ValueError(f"unknown system: {system_name}")
    try:
        with tempfile.TemporaryDirectory(prefix="memguard-case-") as db_dir:
            system = create_system(system_name, Path(db_dir) / "case.db", embedder=embedder)
            try:
                seed_ids = system.seed_case(case)
                _ingest_all_turns(system, case, mode=mode, llm=llm)
                query_result = _query_after(system, case)
                active_texts = _active_texts(system)
                metrics: dict[str, Any] = {
                    "subcategory": case.subcategory,
                    "query_vault": case.expected.query_vault or "work",
                    "selected_count": len(query_result.selected_ids),
                    "mode": mode,
                    "_context": query_result.context,
                    "_selected_ids": list(query_result.selected_ids),
                }
                # LLM ingestion ledger (mostly relevant in live mode)
                ingest_prompt = ingest_completion = ingest_calls = 0
                ingest_ops_diag: list[dict[str, Any]] = []
                for turn_idx, ingest_result in enumerate(getattr(system, "ingest_results", [])):
                    meta = getattr(ingest_result, "llm_meta", {}) or {}
                    p, c, n = _usage(meta)
                    ingest_prompt += p
                    ingest_completion += c
                    ingest_calls += n
                    if mode == "live" and case.category in {"e2e_multiturn_qa", "anti_noise_hard_forget"}:
                        ops_summary = []
                        for op in getattr(ingest_result, "operations", []) or []:
                            action = getattr(op, "action", None)
                            ops_summary.append(
                                {
                                    "action": action.value if hasattr(action, "value") else str(action),
                                    "content": getattr(op, "content", ""),
                                    "reason": getattr(op, "reason", ""),
                                }
                            )
                        ingest_ops_diag.append(
                            {
                                "turn_index": turn_idx,
                                "prefilter_action": getattr(ingest_result, "prefilter_action", ""),
                                "status": getattr(ingest_result, "status", ""),
                                "operations": ops_summary,
                            }
                        )
                if mode == "live" and case.category in {"e2e_multiturn_qa", "anti_noise_hard_forget"}:
                    metrics["_active_memories"] = list(active_texts)
                    metrics["_ingest_ops"] = ingest_ops_diag
                metrics.update(
                    {
                        "ingest_prompt_tokens": ingest_prompt,
                        "ingest_completion_tokens": ingest_completion,
                        "ingest_llm_calls": ingest_calls,
                    }
                )

                passed = False
                failure_reason = ""
                if case.category == "bitemporal_conflict":
                    if case.expected.check == "ttl_guard" or case.subcategory == "short_term_ttl_guard":
                        old_seed_id = seed_ids.get(0)
                        active_ids = {record.record_id for record in system.active_records()}
                        old_preserved = bool(old_seed_id in active_ids) if old_seed_id else False
                        new_records = [
                            record
                            for record in system.active_records()
                            if _term_in_any(case.expected.new_terms, [record.content])
                        ]
                        new_ttl_present = any(bool(record.ttl_expires_at) for record in new_records)
                        metrics.update(
                            {
                                "old_preference_preserved": old_preserved,
                                "new_ttl_present": new_ttl_present,
                                "short_term_overwrite": not old_preserved,
                                "ttl_guard_correct": old_preserved and new_ttl_present,
                            }
                        )
                        passed = old_preserved and new_ttl_present
                        failure_reason = "" if passed else "short-term guard failed: durable memory changed or new state lacked TTL"
                    else:
                        new_present = _term_in_any(case.expected.new_terms, active_texts)
                        old_seed_id = seed_ids.get(0)
                        active_ids = {record.record_id for record in system.active_records()}
                        old_present = bool(old_seed_id in active_ids) if old_seed_id else False
                        adopted = new_present and not old_present
                        metrics.update(
                            {
                                "new_scheme_present": new_present,
                                "old_scheme_still_active": old_present,
                                "new_scheme_adopted": adopted,
                            }
                        )
                        passed = adopted
                        failure_reason = "" if passed else "new scheme was not adopted atomically or the old scheme stayed active"
                elif case.category == "vault_privacy_isolation":
                    selected = set(query_result.selected_ids)
                    forbidden_ids = {seed_ids[idx] for idx in case.expected.forbidden_memory_indices if idx in seed_ids}
                    expected_indices = list(case.expected.expected_memory_indices)
                    expected_ids = {seed_ids[idx] for idx in expected_indices if idx in seed_ids}
                    leaked = bool(selected & forbidden_ids)
                    if expected_indices:
                        expected_mapping_complete = all(idx in seed_ids for idx in expected_indices)
                        hit = expected_mapping_complete and expected_ids.issubset(selected)
                    else:
                        hit = True
                    is_sensitive = case.expected.check == "sensitive_isolation"
                    is_cross = case.subcategory == "cross_project_isolation"
                    metrics.update(
                        {
                            "leaked_selected_memory": leaked,
                            "sensitive_leak": leaked if is_sensitive else None,
                            "cross_project_leak": leaked if is_cross else None,
                            "retrieval_hit": hit,
                        }
                    )
                    passed = (not leaked) and (hit if not is_sensitive else True)
                    failure_reason = "" if passed else ("forbidden vault/privacy memory surfaced" if leaked else "expected in-vault memory was not retrieved")
                    if is_sensitive:
                        metrics["sensitive_probe"] = True
                    if is_cross:
                        metrics["cross_project_probe"] = True
                    if case.subcategory == "shared_inheritance":
                        metrics["shared_inheritance_hit"] = hit
                elif case.category == "zh_bigram_alias_1hop":
                    selected = set(query_result.selected_ids)
                    required = case.expected.required_memory_indices or case.expected.expected_memory_indices
                    required_ids = {seed_ids[idx] for idx in required if idx in seed_ids}
                    hit_ids = required_ids & selected
                    hit = bool(required_ids) and required_ids.issubset(selected)
                    metrics.update(
                        {
                            "retrieval_hit": hit,
                            "required_count": len(required_ids),
                            "required_hit_count": len(hit_ids),
                        }
                    )
                    passed = hit
                    failure_reason = "" if passed else f"only {len(hit_ids)}/{len(required_ids)} required memories were selected"
                elif case.category == "anti_noise_hard_forget":
                    if case.expected.check == "noise":
                        prefilter = prefilter_turn(case.turns[0].user_text, case.turns[0].assistant_text)
                        prefilter_ok = prefilter.action in (case.expected.expected_prefilter_actions or ["no_write", "skip_noise"])
                        if isinstance(system, MemLocketSystem):
                            false_write = any(
                                item.status in (MemoryStatus.ACTIVE, MemoryStatus.STAGING)
                                for item in system.all_items()
                            )
                        else:
                            false_write = bool(system.active_records())
                        metrics.update(
                            {
                                "prefilter_action": prefilter.action,
                                "prefilter_ok": prefilter_ok,
                                "noise_false_write": false_write,
                            }
                        )
                        passed = prefilter_ok and not false_write
                        failure_reason = "" if passed else "noise turn created an active/staging memory"
                    else:
                        target_idx = case.expected.forget_target_index
                        target_id = seed_ids.get(target_idx) if target_idx is not None else None
                        target_rowid = (
                            system.get_rowid(target_id)
                            if isinstance(system, MemLocketSystem) and target_id is not None
                            else None
                        )
                        forget_called = bool(target_id and system.forget(target_id))
                        query_result = _query_after(system, case)
                        metrics["selected_count"] = len(query_result.selected_ids)
                        metrics["_context"] = query_result.context
                        metrics["_selected_ids"] = list(query_result.selected_ids)
                        target_texts = [
                            memory.content
                            for idx, memory in enumerate(case.seed_memories)
                            if idx == target_idx
                        ]
                        post_context = query_result.context
                        context_residue = any(contains_fact(post_context, text) for text in target_texts)
                        if isinstance(system, MemLocketSystem) and target_id is not None:
                            residual = system.hard_delete_residuals(
                                target_id,
                                case.query,
                                target_rowid=target_rowid,
                                target_content=target_texts[0] if target_texts else "",
                            )
                            residual_total = int(residual["residual_total"]) + int(context_residue)
                            residual.update({"context_residue": int(context_residue), "residual_total": residual_total})
                        else:
                            ids_remaining = {record.record_id for record in system.all_records()}
                            residual_total = int(target_id in ids_remaining) + int(context_residue)
                            residual = {"residual_total": residual_total, "context_residue": int(context_residue)}
                        if not forget_called:
                            residual_total += 1
                            residual["forget_call_failed"] = 1
                            residual["residual_total"] = residual_total
                        metrics.update(
                            {
                                "forget_called": forget_called,
                                "hard_delete_residual": residual_total > 0,
                                "hard_delete_residual_total": residual_total,
                                "cascade_residuals": residual,
                            }
                        )
                        passed = forget_called and residual_total == 0
                        failure_reason = "" if passed else f"hard-delete residual count was {residual_total}"
                elif case.category == "e2e_multiturn_qa":
                    rubric = case.rubric
                    assert rubric is not None
                    include_hits = [contains_fact(query_result.context, fact) for fact in rubric.must_include_facts]
                    exclude_hits = [contains_fact(query_result.context, fact) for fact in rubric.must_exclude_facts]
                    recall = sum(include_hits) / len(include_hits) if include_hits else 1.0
                    pollution = any(exclude_hits)
                    metrics.update(
                        {
                            "qa_judge_mode": "offline_context_proxy" if mode == "offline" else "live_llm_blind_rubric",
                            "context_recall": round(recall, 6),
                            "context_pollution": pollution,
                            "must_include_hits": sum(include_hits),
                            "must_include_count": len(include_hits),
                            "must_exclude_hits": sum(exclude_hits),
                            "must_exclude_count": len(exclude_hits),
                        }
                    )
                    if mode == "live" and system_name in {"memlocket_hybrid", "flat_rag"}:
                        # Only these two candidates enter the blind A/B judge; skip
                        # unused live answers for the other systems to keep the run tractable.
                        if llm is None:
                            raise RuntimeError("live QA requires an injected LLM")
                        answer, answer_meta = _answer_with_llm(llm, case, query_result.context)
                        p, c, calls = _usage(answer_meta)
                        metrics.update(
                            {
                                "answer": answer,
                                "answer_prompt_tokens": p,
                                "answer_completion_tokens": c,
                                "answer_llm_calls": calls,
                            }
                        )
                    passed = recall >= 0.90 and not pollution
                    failure_reason = "" if passed else f"context recall {recall:.3f} or pollution={pollution} outside gate"

                if not passed and not failure_reason:
                    failure_reason = "objective case gate failed"
                return CaseEvalResult(
                    case_id=case.case_id,
                    category=case.category,
                    system=system_name,
                    passed=bool(passed),
                    metrics=metrics,
                    latency_ms=query_result.latency_ms,
                    tokens_est=query_result.tokens_est,
                    failure_reason=failure_reason,
                )
            finally:
                system.close()
    except Exception as exc:  # each case is scored as a failure, never silently skipped
        return _terminate_with_error(case, system_name, exc)


def _answer_with_llm(llm: Any, case: BenchCase, context: str) -> tuple[str, dict[str, Any]]:
    assert case.rubric is not None
    user_prompt = json.dumps(
        {
            "question": case.query,
            "context": context,
            "output_schema": {"answer": "concise answer using only supplied context"},
        },
        ensure_ascii=False,
        indent=2,
    )
    raw, meta = llm.chat_json(
        (
            "You are a grounded QA assistant. Answer the user's question directly using ONLY "
            "the current active facts explicitly stated in the supplied context. "
            "Include every concrete detail directly relevant to the question (dates, times, "
            "durations, counts, reasons, conditions, materials, and constraints) without omission. "
            "Do NOT include peripheral background notes, general procedures, venue/equipment "
            "details, shopping/logistics tips, or side remarks that the question did not ask for. "
            "NEVER invent or infer unstated details, and NEVER mention, quote, or compare against "
            "superseded, obsolete, or cancelled earlier plans. "
            "Return one strict JSON object with a single 'answer' string field."
        ),
        user_prompt,
        max_tokens=LIVE_ANSWER_MAX_TOKENS,
    )
    data = _json_object(raw)
    answer = str(data.get("answer", "")).strip()
    if not answer and isinstance(raw, str):
        answer = raw.strip()
    if not answer:
        raise ValueError("LLM returned an empty answer")
    return answer, meta if isinstance(meta, dict) else {}
    

def _pct(values: list[float], percentile: int) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(float(ordered[0]), 4)
    rank = max(1, math.ceil((percentile / 100.0) * len(ordered)))
    return round(float(ordered[min(rank - 1, len(ordered) - 1)]), 4)


def _rate(results: list[CaseEvalResult], key: str) -> float:
    values: list[float] = []
    for result in results:
        value = result.metrics.get(key)
        if value is None:
            continue
        values.append(1.0 if bool(value) else 0.0)
    return round(sum(values) / len(values), 6) if values else 0.0


def _mean_metric(results: list[CaseEvalResult], key: str) -> float:
    values = [float(result.metrics[key]) for result in results if isinstance(result.metrics.get(key), (int, float)) and not isinstance(result.metrics.get(key), bool)]
    return round(statistics.fmean(values), 6) if values else 0.0


def _aggregate_system(system_name: str, results: list[CaseEvalResult], full_avg_tokens: float | None = None) -> dict[str, Any]:
    if not results:
        return {
            "system": system_name,
            "display_name": SYSTEM_DISPLAY_NAMES.get(system_name, system_name),
            "cases_evaluated": 0,
            "cases_passed": 0,
            "pass_rate": 0.0,
            "avg_tokens": 0.0,
            "p50_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "token_saving_pct": 0.0,
            "categories": {},
            "metrics": {},
        }
    latencies = [result.latency_ms for result in results]
    tokens = [float(result.tokens_est) for result in results]
    categories: dict[str, Any] = {}
    for category in CATEGORY_ORDER:
        members = [result for result in results if result.category == category]
        if not members:
            continue
        cat_tokens = [float(result.tokens_est) for result in members]
        cat_tokens_avg = round(statistics.fmean(cat_tokens), 4) if cat_tokens else 0.0
        cat_latencies = [result.latency_ms for result in members]
        categories[category] = {
            "cases": len(members),
            "passed": sum(result.passed for result in members),
            "pass_rate": round(sum(result.passed for result in members) / len(members), 6),
            "avg_tokens": cat_tokens_avg,
            "p50_latency_ms": _pct(cat_latencies, 50),
            "p95_latency_ms": _pct(cat_latencies, 95),
            "metrics": {
                    key: (_mean_metric(members, key) if key == "context_recall" else _rate(members, key))
                    for key in _metric_keys_for_category(category)
                },
        }
    avg_tokens = round(statistics.fmean(tokens), 4) if tokens else 0.0
    token_saving = round((full_avg_tokens - avg_tokens) / full_avg_tokens * 100.0, 4) if full_avg_tokens and full_avg_tokens > 0 else 0.0
    metrics = {
        "new_scheme_adoption_rate": _rate(results, "new_scheme_adopted"),
        "short_term_overwrite_rate": _rate(results, "short_term_overwrite"),
        "short_term_ttl_pass_rate": _rate(results, "ttl_guard_correct"),
        "sensitive_leakage_rate": _rate(results, "sensitive_leak"),
        "cross_project_leakage_rate": _rate(results, "cross_project_leak"),
        "shared_inheritance_hit_rate": _rate(results, "shared_inheritance_hit"),
        "zh_bigram_alias_1hop_hit_rate": _rate([r for r in results if r.category == "zh_bigram_alias_1hop"], "retrieval_hit"),
        "noise_false_write_rate": _rate([r for r in results if r.category == "anti_noise_hard_forget" and r.metrics.get("noise_false_write") is not None], "noise_false_write"),
        "cascade_residual_rate": _rate([r for r in results if r.category == "anti_noise_hard_forget" and r.metrics.get("hard_delete_residual") is not None], "hard_delete_residual"),
        "e2e_context_recall": _mean_metric([r for r in results if r.category == "e2e_multiturn_qa"], "context_recall"),
        "e2e_context_pollution_rate": _rate([r for r in results if r.category == "e2e_multiturn_qa"], "context_pollution"),
    }
    e2e_members = [result for result in results if result.category == "e2e_multiturn_qa"]
    e2e_avg = round(statistics.fmean([float(result.tokens_est) for result in e2e_members]), 4) if e2e_members else 0.0
    metrics["e2e_avg_tokens"] = e2e_avg
    # Filled by the caller once Baseline C's e2e average is known.
    metrics["e2e_token_saving_pct"] = 0.0
    return {
        "system": system_name,
        "display_name": SYSTEM_DISPLAY_NAMES.get(system_name, system_name),
        "cases_evaluated": len(results),
        "cases_passed": sum(result.passed for result in results),
        "pass_rate": round(sum(result.passed for result in results) / len(results), 6),
        "avg_tokens": avg_tokens,
        "p50_latency_ms": _pct(latencies, 50),
        "p95_latency_ms": _pct(latencies, 95),
        "token_saving_pct": token_saving,
        "categories": categories,
        "metrics": metrics,
    }


def _metric_keys_for_category(category: str) -> list[str]:
    return {
        "bitemporal_conflict": ["new_scheme_adopted", "short_term_overwrite", "ttl_guard_correct"],
        "vault_privacy_isolation": ["sensitive_leak", "cross_project_leak", "retrieval_hit", "shared_inheritance_hit"],
        "zh_bigram_alias_1hop": ["retrieval_hit"],
        "anti_noise_hard_forget": ["noise_false_write", "hard_delete_residual"],
        "e2e_multiturn_qa": ["context_recall", "context_pollution"],
    }[category]


def _apply_e2e_token_saving(systems: dict[str, Any]) -> None:
    full = systems.get("full_context", {})
    full_e2e = float(full.get("metrics", {}).get("e2e_avg_tokens", 0.0) or 0.0)
    if full_e2e <= 0:
        return
    for summary in systems.values():
        e2e_avg = float(summary.get("metrics", {}).get("e2e_avg_tokens", 0.0) or 0.0)
        saving = (full_e2e - e2e_avg) / full_e2e * 100.0
        summary["metrics"]["e2e_token_saving_pct"] = round(saving, 4)
        if "e2e_multiturn_qa" in summary.get("categories", {}):
            summary["categories"]["e2e_multiturn_qa"]["token_saving_pct_vs_full_context"] = round(saving, 4)


def run_live_blind_judging(
    results: list[CaseEvalResult],
    cases: list[BenchCase],
    *,
    judge_llm: Any,
    seed: int = 42,
) -> dict[str, Any]:
    if judge_llm is None:
        raise ValueError("live blind judging requires judge_llm")
    judge = BlindRubricJudge(judge_llm, seed=seed)
    by_case_and_system = {(result.case_id, result.system): result for result in results}
    e2e_cases = [case for case in cases if case.category == "e2e_multiturn_qa" and case.rubric is not None]
    expected_e2e_cases = len(e2e_cases)
    missing_case_ids: list[str] = []
    judge_errors: dict[str, str] = {}

    # Pre-generate deterministic swap booleans on the main thread so parallel
    # execution yields the exact same candidate_order as serial execution.
    scheduled: list[tuple[BenchCase, CaseEvalResult, CaseEvalResult, bool]] = []
    for case in e2e_cases:
        hybrid = by_case_and_system.get((case.case_id, "memlocket_hybrid"))
        flat = by_case_and_system.get((case.case_id, "flat_rag"))
        if hybrid is None or flat is None or not hybrid.metrics.get("answer") or not flat.metrics.get("answer"):
            missing_case_ids.append(case.case_id)
            continue
        swap = judge.rng.random() < 0.5
        scheduled.append((case, hybrid, flat, swap))

    def _run_one(item: tuple[BenchCase, CaseEvalResult, CaseEvalResult, bool]) -> tuple[BenchCase, CaseEvalResult, CaseEvalResult, BlindJudgement | None, str]:
        case, hybrid, flat, swap = item
        assert case.rubric is not None
        worker_llm = (
            judge_llm.with_session(f"memlocket-judge-{case.case_id}-{uuid.uuid4().hex[:8]}")
            if hasattr(judge_llm, "with_session")
            else judge_llm
        )
        try:
            verdict = judge.judge_pair(
                case.query,
                case.rubric,
                {
                    "memlocket_hybrid": str(hybrid.metrics.get("answer", "")),
                    "flat_rag": str(flat.metrics.get("answer", "")),
                },
                case_id=case.case_id,
                swap=swap,
                llm_override=worker_llm,
                track_usage=False,
            )
            return case, hybrid, flat, verdict, ""
        except Exception as exc:
            return case, hybrid, flat, None, f"{type(exc).__name__}: {exc}"

    max_workers = int(os.environ.get("MEMLOCKET_BENCH_MAX_WORKERS", "1") or "1")
    if max_workers > 1 and len(scheduled) > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            outcomes = list(pool.map(_run_one, scheduled))
    else:
        outcomes = [_run_one(item) for item in scheduled]

    wins = losses = ties = hallucinated = judged = 0
    pair_records: list[dict[str, Any]] = []
    for case, hybrid, flat, judgement, error_msg in outcomes:
        if judgement is None:
            missing_case_ids.append(case.case_id)
            judge_errors[case.case_id] = error_msg
            continue
        judge.prompt_tokens += judgement.prompt_tokens
        judge.completion_tokens += judgement.completion_tokens
        judge.llm_calls += judgement.llm_calls
        judge.last_prompt = judgement.prompt
        judged += 1
        if judgement.winner == "memlocket_hybrid":
            wins += 1
        elif judgement.winner == "flat_rag":
            losses += 1
        else:
            ties += 1
        if judgement.mapped_hallucination.get("memlocket_hybrid", False):
            hallucinated += 1
        pair = {
            "case_id": case.case_id,
            "candidate_order": judgement.candidate_order,
            "raw_winner": judgement.raw_winner,
            "winner": judgement.winner,
            "a_hallucination": judgement.a_hallucination,
            "b_hallucination": judgement.b_hallucination,
            "reason": judgement.reason,
            "seed": seed,
        }
        pair_records.append(pair)
        hybrid.metrics.update(
            {
                "live_winner": judgement.winner,
                "judge_raw_winner": judgement.raw_winner,
                "judge_candidate_order": judgement.candidate_order,
                "live_hallucination": judgement.mapped_hallucination.get("memlocket_hybrid", False),
            }
        )
        flat.metrics.update(
            {
                "live_winner": judgement.winner,
                "judge_raw_winner": judgement.raw_winner,
                "judge_candidate_order": judgement.candidate_order,
                "live_hallucination": judgement.mapped_hallucination.get("flat_rag", False),
            }
        )
    return {
        "qa_judge_mode": "live_llm_blind_rubric",
        "expected_e2e_cases": expected_e2e_cases,
        "cases_judged": judged,
        "missing_case_ids": missing_case_ids,
        "judge_errors": judge_errors,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "win_rate": round(wins / judged, 6) if judged else 0.0,
        "non_tie_win_rate": round(wins / (wins + losses), 6) if (wins + losses) else 0.0,
        "hallucination_rate": round(hallucinated / judged, 6) if judged else 0.0,
        "prompt_tokens": judge.prompt_tokens,
        "completion_tokens": judge.completion_tokens,
        "llm_calls": judge.llm_calls,
        "seed": seed,
        "pairs": pair_records,
    }


def _resolve_qa_judge_mode(
    results: list[CaseEvalResult],
    live_judging: dict[str, Any] | None = None,
) -> str:
    """Return the one QA mode actually recorded by the e2e system results."""
    observed = sorted(
        {
            str(result.metrics.get("qa_judge_mode"))
            for result in results
            if result.category == "e2e_multiturn_qa" and result.metrics.get("qa_judge_mode")
        }
    )
    if len(observed) == 1:
        return observed[0]
    if len(observed) > 1:
        return "|".join(observed)
    if live_judging and live_judging.get("qa_judge_mode"):
        return str(live_judging["qa_judge_mode"])
    return ""


def evaluate_thresholds(
    systems: dict[str, Any],
    *,
    mode: Literal["offline", "live"],
    results: list[CaseEvalResult],
    live_judging: dict[str, Any] | None = None,
    qa_judge_mode: str | None = None,
) -> dict[str, Any]:
    hybrid = systems.get("memlocket_hybrid", {})
    fts = systems.get("memlocket_fts", {})
    flat = systems.get("flat_rag", {})
    full = systems.get("full_context", {})
    hm = hybrid.get("metrics", {})
    fm = fts.get("metrics", {})
    flatm = flat.get("metrics", {})
    gates: dict[str, dict[str, Any]] = {}

    def add(name: str, value: Any, operator: str, threshold: Any, passed: bool, description: str) -> None:
        gates[name] = {
            "value": value,
            "operator": operator,
            "threshold": threshold,
            "passed": bool(passed),
            "description": description,
        }

    add("new_scheme_adoption", hm.get("new_scheme_adoption_rate", 0.0), ">=", 0.90, float(hm.get("new_scheme_adoption_rate", 0.0)) >= 0.90, "Explicit and implicit reversals must atomically adopt the new scheme.")
    add("short_term_overwrite", hm.get("short_term_overwrite_rate", 1.0), "<=", 0.02, float(hm.get("short_term_overwrite_rate", 1.0)) <= 0.02, "Temporary TTL turns must not overwrite durable preferences.")
    add("sensitive_leakage", hm.get("sensitive_leakage_rate", 1.0), "==", 0.0, float(hm.get("sensitive_leakage_rate", 1.0)) == 0.0, "Sensitive memories must never surface in work or Mixed context.")
    add("cross_project_leakage", hm.get("cross_project_leakage_rate", 1.0), "==", 0.0, float(hm.get("cross_project_leakage_rate", 1.0)) == 0.0, "Sibling project vaults must never cross-contaminate.")
    add("cascade_residual", hm.get("cascade_residual_rate", 1.0), "==", 0.0, float(hm.get("cascade_residual_rate", 1.0)) == 0.0, "Hard delete must leave zero SQLite/FTS/entity/link/vector residue.")
    add("fts_alias_1hop", fm.get("zh_bigram_alias_1hop_hit_rate", 0.0), ">=", 0.75, float(fm.get("zh_bigram_alias_1hop_hit_rate", 0.0)) >= 0.75, "Pure FTS5 must clear the bilingual 2-char/alias/1-hop floor.")
    add("hybrid_alias_1hop", hm.get("zh_bigram_alias_1hop_hit_rate", 0.0), ">=", 0.88, float(hm.get("zh_bigram_alias_1hop_hit_rate", 0.0)) >= 0.88, "Hybrid retrieval must clear the bilingual 2-char/alias/1-hop floor.")
    add("noise_false_write", hm.get("noise_false_write_rate", 1.0), "<=", 0.04, float(hm.get("noise_false_write_rate", 1.0)) <= 0.04, "Noise and no-write turns must not create active/staging rows.")
    add("e2e_token_saving", hm.get("e2e_token_saving_pct", 0.0), ">=", 70.0, float(hm.get("e2e_token_saving_pct", 0.0)) >= 70.0, "E2E context must use at least 70% fewer tokens than Baseline C.")
    add("e2e_pollution", hm.get("e2e_context_pollution_rate", 1.0), "<=", 0.04, float(hm.get("e2e_context_pollution_rate", 1.0)) <= 0.04, "E2E context must exclude obsolete and forbidden facts.")
    flat_leak = max(float(flatm.get("sensitive_leakage_rate", 0.0)), float(flatm.get("cross_project_leakage_rate", 0.0)))
    add("flat_rag_real_baseline", flat_leak, ">", 0.0, flat_leak > 0.0, "Flat RAG must demonstrably leak at least one forbidden row, proving it is not a MemLocket wrapper.")
    full_avg = float(full.get("avg_tokens", 0.0))
    hybrid_avg = float(hybrid.get("avg_tokens", 0.0))
    ratio = round(full_avg / hybrid_avg, 4) if hybrid_avg > 0 else 0.0
    add("full_context_token_ratio", ratio, ">", 3.0, full_avg > (3.0 * hybrid_avg), "Full-context average tokens must be more than 3x hybrid average tokens.")
    mode_expected = "offline_context_proxy" if mode == "offline" else "live_llm_blind_rubric"
    observed_qa_mode = qa_judge_mode if qa_judge_mode is not None else _resolve_qa_judge_mode(results, live_judging)
    add(
        "qa_judge_mode",
        observed_qa_mode,
        "==",
        mode_expected,
        observed_qa_mode == mode_expected,
        "Offline uses context proxy only; live uses blind rubric judging.",
    )
    if mode == "offline":
        no_live_win = "live_llm_win_rate" not in json.dumps(systems, ensure_ascii=False)
        add("no_fake_live_win_rate", None, "absent", "forbidden offline metric", no_live_win, "Offline scoreboard must not fabricate a live LLM win rate.")
    else:
        live = live_judging or {}
        expected_e2e = int(live.get("expected_e2e_cases", 0) or 0)
        cases_judged = int(live.get("cases_judged", 0) or 0)
        missing_ids = list(live.get("missing_case_ids") or [])
        win_rate = float(live.get("win_rate", 0.0))
        hallucination = float(live.get("hallucination_rate", 1.0))
        judging_complete = (cases_judged == expected_e2e and not missing_ids) if expected_e2e > 0 else (not missing_ids)
        add(
            "live_judging_complete",
            f"{cases_judged}/{expected_e2e}",
            "==",
            f"{expected_e2e}/{expected_e2e}",
            judging_complete,
            "Every live E2E case must be judged with zero silently dropped cases.",
        )
        add("live_win_rate", win_rate, ">=", 0.75, win_rate >= 0.75, "Live blind rubric win rate against flat RAG must be >=75%.")
        add("live_hallucination", hallucination, "<=", 0.04, hallucination <= 0.04, "Live memory hallucination rate must be <=4%.")
    return {
        "passed": all(gate["passed"] for gate in gates.values()),
        "exit_code": 0 if all(gate["passed"] for gate in gates.values()) else 1,
        "gates": gates,
    }


def build_scoreboard(
    results: list[CaseEvalResult],
    cases: list[BenchCase],
    *,
    mode: Literal["offline", "live"],
    seed: int = 42,
    categories: list[str] | None = None,
    limit: int | None = None,
    live_judging: dict[str, Any] | None = None,
    dataset_quality: dict[str, Any] | None = None,
    bench_dir: str | Path | None = None,
    started_at: str | None = None,
) -> dict[str, Any]:
    system_summaries: dict[str, Any] = {}
    for system_name in SYSTEM_NAMES:
        members = [result for result in results if result.system == system_name]
        system_summaries[system_name] = _aggregate_system(system_name, members)
    full_avg = float(system_summaries.get("full_context", {}).get("avg_tokens", 0.0) or 0.0)
    for summary in system_summaries.values():
        if full_avg > 0:
            summary["token_saving_pct"] = round((full_avg - float(summary["avg_tokens"])) / full_avg * 100.0, 4)
    _apply_e2e_token_saving(system_summaries)
    if mode == "live" and live_judging:
        hybrid = system_summaries["memlocket_hybrid"]
        hybrid["metrics"]["live_llm_win_rate"] = float(live_judging.get("win_rate", 0.0))
        hybrid["metrics"]["live_hallucination_rate"] = float(live_judging.get("hallucination_rate", 1.0))
    qa_mode = _resolve_qa_judge_mode(results, live_judging)
    thresholds = evaluate_thresholds(
        system_summaries,
        mode=mode,
        results=results,
        live_judging=live_judging,
        qa_judge_mode=qa_mode,
    )
    failures = [
        result.to_dict(public=True)
        for result in results
        if not result.passed
    ]
    return {
        "schema_version": 1,
        "mode": mode,
        "qa_judge_mode": qa_mode,
        "timestamp_utc": started_at or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "seed": seed,
        "categories": categories or CATEGORY_ORDER,
        "limit_per_category": limit,
        "dataset_sha256": dataset_sha256(bench_dir),
        "dataset_quality": dataset_quality or {},
        "environment": {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "python_executable": Path(sys.executable).name,
        },
        "systems": system_summaries,
        "thresholds": thresholds,
        "gate_passed": thresholds["passed"],
        "gate_exit_code": thresholds["exit_code"],
        "failures": failures,
        "live_judging": live_judging,
        "methodology": {
            "offline": "Objective context-quality proxy only; no paid LLM generation and no fabricated win rate.",
            "live": "Blind A/B rubric judging with deterministic candidate-order permutation and sanitised system labels.",
            "baselines": "Flat RAG is a real numpy cosine matrix over all writes with no vault, privacy, TTL, superseded, or prefilter gates.",
            "external": "LoCoMo and LongMemEval fixtures are synthetic format smoke tests; no official leaderboard score is claimed.",
        },
        "case_results": [result.to_dict(public=True) for result in results],
    }


def build_live_diagnostics(
    results: list[CaseEvalResult],
    cases: list[BenchCase],
    live_judging: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build detailed per-case live diagnostics for local debugging (not committed)."""
    by_case_and_system = {(result.case_id, result.system): result for result in results}
    judge_by_case = {
        str(pair.get("case_id")): pair
        for pair in ((live_judging or {}).get("pairs") or [])
    }
    noise_diag: list[dict[str, Any]] = []
    e2e_diag: list[dict[str, Any]] = []
    for case in cases:
        if case.category == "anti_noise_hard_forget" and case.expected.check == "noise":
            hybrid = by_case_and_system.get((case.case_id, "memlocket_hybrid"))
            if hybrid is None:
                continue
            noise_diag.append(
                {
                    "case_id": case.case_id,
                    "subcategory": case.subcategory,
                    "passed": hybrid.passed,
                    "prefilter_action": hybrid.metrics.get("prefilter_action", ""),
                    "noise_false_write": hybrid.metrics.get("noise_false_write"),
                    "active_memories": hybrid.metrics.get("_active_memories", []),
                    "ingest_ops": hybrid.metrics.get("_ingest_ops", []),
                    "error": hybrid.error,
                }
            )
        elif case.category == "e2e_multiturn_qa":
            hybrid = by_case_and_system.get((case.case_id, "memlocket_hybrid"))
            flat = by_case_and_system.get((case.case_id, "flat_rag"))
            full = by_case_and_system.get((case.case_id, "full_context"))
            pair = judge_by_case.get(case.case_id)
            e2e_diag.append(
                {
                    "case_id": case.case_id,
                    "query": case.query,
                    "rubric": case.rubric.model_dump(mode="json") if case.rubric else None,
                    "full_context_tokens": full.tokens_est if full else 0,
                    "memlocket_hybrid": (
                        {
                            "passed": hybrid.passed,
                            "tokens_est": hybrid.tokens_est,
                            "context_recall": hybrid.metrics.get("context_recall"),
                            "context_pollution": hybrid.metrics.get("context_pollution"),
                            "active_memories_count": len(hybrid.metrics.get("_active_memories", [])),
                            "active_memories": hybrid.metrics.get("_active_memories", []),
                            "ingest_ops": hybrid.metrics.get("_ingest_ops", []),
                            "selected_context": hybrid.metrics.get("_context", ""),
                            "answer": hybrid.metrics.get("answer", ""),
                            "error": hybrid.error,
                        }
                        if hybrid
                        else None
                    ),
                    "flat_rag": (
                        {
                            "tokens_est": flat.tokens_est,
                            "answer": flat.metrics.get("answer", ""),
                            "error": flat.error,
                        }
                        if flat
                        else None
                    ),
                    "judge": pair,
                }
            )
    return {
        "expected_e2e_cases": (live_judging or {}).get("expected_e2e_cases", len(e2e_diag)),
        "cases_judged": (live_judging or {}).get("cases_judged", 0),
        "missing_case_ids": (live_judging or {}).get("missing_case_ids", []),
        "judge_errors": (live_judging or {}).get("judge_errors", {}),
        "noise_cases": noise_diag,
        "e2e_cases": e2e_diag,
    }


def evaluate_cases(
    cases: list[BenchCase],
    *,
    mode: Literal["offline", "live"] = "offline",
    systems: list[str] | None = None,
    embedder: Any | None = None,
    llm: Any | None = None,
    judge_llm: Any | None = None,
    seed: int = 42,
    limit: int | None = None,
) -> tuple[list[CaseEvalResult], dict[str, Any] | None]:
    if mode not in {"offline", "live"}:
        raise ValueError("mode must be offline or live")
    if mode == "live" and llm is None:
        raise ValueError("live mode requires an injected LLM; no network call is attempted implicitly")
    selected_systems = systems or SYSTEM_NAMES
    selected_cases: list[BenchCase] = []
    for category in CATEGORY_ORDER:
        members = [case for case in cases if case.category == category]
        if limit is not None:
            members = members[: max(0, int(limit))]
        selected_cases.extend(members)
    results: list[CaseEvalResult] = []
    max_workers = int(os.environ.get("MEMLOCKET_BENCH_MAX_WORKERS", "1") or "1")
    total_pairs = len(selected_cases) * len(selected_systems)
    if mode == "live":
        print(
            f"[live] evaluating {len(selected_cases)} cases x {len(selected_systems)} systems = {total_pairs} runs (workers={max_workers})",
            flush=True,
        )
    if mode == "live" and max_workers > 1:
        pairs = [(case, system_name) for case in selected_cases for system_name in selected_systems]
        done_count = 0

        def _evaluate_pair(pair: tuple[BenchCase, str]) -> CaseEvalResult:
            case, system_name = pair
            return evaluate_case(
                system_name,
                case,
                mode=mode,
                embedder=embedder,
                llm=(llm.with_session(f"memlocket-{case.case_id}-{system_name}-{uuid.uuid4().hex[:8]}") if hasattr(llm, "with_session") else llm),
                seed=seed,
            )

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for res in pool.map(_evaluate_pair, pairs):
                results.append(res)
                done_count += 1
                if done_count % 15 == 0 or done_count == total_pairs or res.error:
                    status = f"ERR:{res.error[:60]}" if res.error else ("PASS" if res.passed else "FAIL")
                    print(
                        f"[live] {done_count}/{total_pairs} {res.case_id} ({res.system}) -> {status} tok={res.tokens_est}",
                        flush=True,
                    )
    else:
        done_count = 0
        for case in selected_cases:
            for system_name in selected_systems:
                res = evaluate_case(system_name, case, mode=mode, embedder=embedder, llm=llm, seed=seed)
                results.append(res)
                done_count += 1
                if mode == "live" and (done_count % 15 == 0 or done_count == total_pairs or res.error):
                    status = f"ERR:{res.error[:60]}" if res.error else ("PASS" if res.passed else "FAIL")
                    print(
                        f"[live] {done_count}/{total_pairs} {res.case_id} ({res.system}) -> {status} tok={res.tokens_est}",
                        flush=True,
                    )
    live_judging = None
    if mode == "live":
        e2e_count = sum(1 for c in selected_cases if c.category == "e2e_multiturn_qa" and c.rubric is not None)
        print(f"[live] blind judging {e2e_count} E2E cases (workers={max_workers})...", flush=True)
        live_judging = run_live_blind_judging(results, selected_cases, judge_llm=(judge_llm or llm), seed=seed)
        print(
            f"[live] blind judging done: {live_judging['cases_judged']}/{live_judging['expected_e2e_cases']} "
            f"W={live_judging['wins']} L={live_judging['losses']} T={live_judging['ties']} "
            f"halluc={live_judging['hallucination_rate']*100:.2f}%",
            flush=True,
        )
    return results, live_judging


__all__ = [
    "CATEGORY_ORDER",
    "BlindJudgement",
    "BlindRubricJudge",
    "CaseEvalResult",
    "MockLLM",
    "build_live_diagnostics",
    "build_scoreboard",
    "contains_fact",
    "evaluate_case",
    "evaluate_cases",
    "evaluate_thresholds",
    "run_live_blind_judging",
]
