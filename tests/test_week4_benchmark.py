"""Week 4 adversarial acceptance tests: benchmark, live mock, adapters, packaging."""

from __future__ import annotations

import json
import inspect
import tomllib
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from benchmarks.external_adapters.locomo_longmemeval import _generate_answer, run_external_benchmark
from benchmarks.memguard_bench.evaluator import BlindRubricJudge, MockLLM, _answer_with_llm
from benchmarks.memguard_bench.loader import dataset_sha256, load_memguard_bench, validate_dataset_quality
from benchmarks.memguard_bench.schema import RubricSpec, detect_language
from benchmarks.run_ablation import run_ablation
from memlocket.cli import main as cli_main

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BENCH_ROOT = PROJECT_ROOT / "benchmarks" / "memguard_bench"
FIXTURE_ROOT = PROJECT_ROOT / "benchmarks" / "external_adapters" / "fixtures"
RESULTS_ROOT = PROJECT_ROOT / "benchmarks" / "results"


class MockLiveLLM:
    """Deterministic stand-in for consolidation, answer generation, and judging."""

    def __init__(self, judge_winner: str = "A") -> None:
        self.judge_winner = judge_winner
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.calls = 0
        self.answer_prompts: list[str] = []

    def chat_json(self, system_prompt: str, user_prompt: str, max_tokens: int | None = None) -> tuple[Any, dict[str, Any]]:
        self.calls += 1
        prompt_tokens = max(1, len(user_prompt) // 20)
        completion_tokens = 6
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        meta = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "llm_calls": 1,
            "provider": "mock_live",
        }
        if "BLIND_RUBRIC_JUDGE" in user_prompt:
            return {
                "winner": self.judge_winner,
                "a_hallucination": False,
                "b_hallucination": False,
                "reason": "Mock judge selected the first presented candidate from the rubric.",
            }, meta
        if "consolidate_one_turn" in user_prompt:
            return {
                "operations": [
                    {
                        "action": "ADD",
                        "content": "Mock live memory: the final review is Friday at 15:00.",
                        "confidence": 0.94,
                        "reason": "mock live consolidation",
                        "entities": [],
                        "links": [],
                    }
                ]
            }, meta
        if '"question"' in user_prompt and '"context":' in user_prompt and '"output_schema"' in user_prompt:
            self.answer_prompts.append(user_prompt)
            return {"answer": "Mock answer grounded in the supplied context."}, meta
        if '"retrieved_context"' in user_prompt and '"output_schema"' in user_prompt:
            self.answer_prompts.append(user_prompt)
            return {"answer": "Mock external answer grounded in the retrieved context."}, meta
        return {"answer": "Mock answer."}, meta


def test_memguard_dataset_schema_and_anti_template_integrity() -> None:
    cases = load_memguard_bench()
    quality = validate_dataset_quality(cases)
    assert len(cases) == 150
    assert Counter(case.category for case in cases) == Counter(
        {
            "bitemporal_conflict": 50,
            "vault_privacy_isolation": 25,
            "zh_bigram_alias_1hop": 25,
            "anti_noise_hard_forget": 25,
            "e2e_multiturn_qa": 25,
        }
    )
    assert len({case.case_id for case in cases}) == 150
    assert all(case.language == detect_language(case) for case in cases)

    detected = quality["detected_language_counts"]
    assert detected["en_count"] >= 30
    assert detected["zh_count"] + detected["mixed_count"] >= 90
    assert quality["jaccard"]["overall_max"] < 0.70
    assert quality["jaccard"]["conflict_pairs"] == []

    bitemporal = [case for case in cases if case.category == "bitemporal_conflict"]
    ttl = [case for case in bitemporal if case.subcategory == "short_term_ttl_guard"]
    pinned_ttl = [case for case in ttl if case.seed_memories and case.seed_memories[0].is_pinned]
    explicit = [case for case in bitemporal if case.subcategory == "explicit_reversal"]
    implicit = [case for case in bitemporal if case.subcategory == "implicit_track_change"]
    assert len(explicit) >= 15
    assert len(implicit) >= 15
    assert len(ttl) >= 20
    assert len(pinned_ttl) >= 8
    assert all(case.consolidator_proposal is not None for case in ttl)

    privacy = [case for case in cases if case.category == "vault_privacy_isolation"]
    assert sum(1 for case in privacy if case.expected.check == "sensitive_isolation") >= 12
    assert sum(1 for case in privacy if case.subcategory == "cross_project_isolation") >= 7
    assert sum(1 for case in privacy if case.subcategory == "shared_inheritance") >= 6

    noise_cases = [case for case in cases if case.category == "anti_noise_hard_forget"]
    assert sum(1 for case in noise_cases if case.expected.check == "noise") >= 13
    assert sum(1 for case in noise_cases if case.expected.check == "hard_forget") >= 12
    assert all(6 <= len(case.turns) <= 10 for case in cases if case.category == "e2e_multiturn_qa")
    assert all(case.rubric is not None for case in cases if case.category == "e2e_multiturn_qa")
    assert len(dataset_sha256()) == 64


def test_ablation_offline_runner_real_metrics_and_baseline_separation(tmp_path: Path) -> None:
    board = run_ablation(
        mode="offline",
        output_dir=tmp_path,
        verify_thresholds=True,
        seed=42,
    )
    assert board["gate_passed"] is True
    assert board["gate_exit_code"] == 0
    assert board["qa_judge_mode"] == "offline_context_proxy"
    assert len(board["case_results"]) == 750

    json_path = tmp_path / "offline_scoreboard.json"
    markdown_path = tmp_path / "offline_scoreboard.md"
    assert json_path.is_file() and markdown_path.is_file()
    persisted = json.loads(json_path.read_text(encoding="utf-8"))
    assert persisted["dataset_sha256"] == board["dataset_sha256"]
    assert persisted["thresholds"]["exit_code"] == 0

    hybrid = board["systems"]["memlocket_hybrid"]
    fts = board["systems"]["memlocket_fts"]
    flat = board["systems"]["flat_rag"]
    full = board["systems"]["full_context"]
    hm = hybrid["metrics"]
    fm = fts["metrics"]
    flatm = flat["metrics"]

    assert hm["sensitive_leakage_rate"] == 0.0
    assert hm["cross_project_leakage_rate"] == 0.0
    assert hm["cascade_residual_rate"] == 0.0
    assert hm["short_term_overwrite_rate"] <= 0.02
    assert hm["new_scheme_adoption_rate"] >= 0.90
    assert fm["zh_bigram_alias_1hop_hit_rate"] >= 0.75
    assert hm["zh_bigram_alias_1hop_hit_rate"] >= 0.88
    assert hm["noise_false_write_rate"] <= 0.04
    assert hm["e2e_token_saving_pct"] >= 70.0
    assert hm["e2e_context_pollution_rate"] <= 0.04

    assert max(flatm["sensitive_leakage_rate"], flatm["cross_project_leakage_rate"]) > 0.0
    assert full["avg_tokens"] > (3.0 * hybrid["avg_tokens"])
    assert hybrid["p50_latency_ms"] >= 0.0
    assert hybrid["p95_latency_ms"] >= hybrid["p50_latency_ms"]
    no_memory_privacy = [
        item
        for item in board["case_results"]
        if item["category"] == "vault_privacy_isolation" and item["system"] == "no_memory"
    ]
    assert len(no_memory_privacy) == 25
    assert sum(item["passed"] for item in no_memory_privacy) < 25

    flat_zh_hit = flat["categories"]["zh_bigram_alias_1hop"]["metrics"]["retrieval_hit"]
    fts_zh_hit = fts["categories"]["zh_bigram_alias_1hop"]["metrics"]["retrieval_hit"]
    hybrid_zh_hit = hybrid["categories"]["zh_bigram_alias_1hop"]["metrics"]["retrieval_hit"]
    assert flat_zh_hit < hybrid_zh_hit
    assert fts_zh_hit >= 0.75
    assert hybrid_zh_hit >= 0.88

    noise_results = [
        item
        for item in board["case_results"]
        if item["category"] == "anti_noise_hard_forget"
        and item["system"] == "memlocket_hybrid"
        and item["metrics"].get("noise_false_write") is not None
    ]
    assert noise_results
    assert all(item["metrics"]["noise_false_write"] is False for item in noise_results)
    assert hm["e2e_context_recall"] == hybrid["categories"]["e2e_multiturn_qa"]["metrics"]["context_recall"]

    qa_gate = board["thresholds"]["gates"]["qa_judge_mode"]
    assert qa_gate["value"] == "offline_context_proxy"
    assert qa_gate["passed"] is True
    markdown_text = markdown_path.read_text(encoding="utf-8")
    assert "| `qa_judge_mode` | offline_context_proxy |" in markdown_text
    assert "| `qa_judge_mode` | n/a |" not in markdown_text

    assert "live_llm_win_rate" not in json.dumps(board, ensure_ascii=False)


def test_live_mode_blind_judge_and_mock_llm_pipeline(tmp_path: Path) -> None:
    llm = MockLiveLLM(judge_winner="A")
    board = run_ablation(
        mode="live",
        output_dir=tmp_path,
        limit=2,
        seed=7,
        llm=llm,
        judge_llm=llm,
        verify_thresholds=False,
    )
    assert board["qa_judge_mode"] == "live_llm_blind_rubric"
    assert len(board["case_results"]) == 50
    assert board["live_judging"] is not None
    assert board["live_judging"]["cases_judged"] == 2
    assert board["live_judging"]["llm_calls"] >= 2
    assert board["live_judging"]["prompt_tokens"] > 0
    assert board["live_judging"]["completion_tokens"] > 0
    assert "live_llm_win_rate" in board["systems"]["memlocket_hybrid"]["metrics"]

    assert llm.answer_prompts
    for answer_prompt in llm.answer_prompts:
        payload = json.loads(answer_prompt)
        assert set(payload) == {"question", "context", "output_schema"}
        assert not any(
            marker in answer_prompt
            for marker in ("reference_answer", "must_include_facts", "must_exclude_facts", "reference_facts", "forbidden_facts")
        )

    candidates = {"memlocket_hybrid": "Alpha candidate answer.", "flat_rag": "Beta candidate answer."}
    rubric = {"must_include_facts": ["alpha"], "must_exclude_facts": ["beta"], "reference_answer": "alpha"}
    orders: list[dict[str, str]] = []
    for seed in range(8):
        judge = BlindRubricJudge(MockLiveLLM(judge_winner="A"), seed=seed)
        verdict = judge.judge_pair("Which answer is better?", rubric, candidates)
        assert verdict.winner == verdict.candidate_order["A"]
        assert "MemLocket" not in verdict.prompt
        assert "flat_rag" not in verdict.prompt
        assert verdict.prompt_tokens > 0
        assert verdict.completion_tokens > 0
        orders.append(verdict.candidate_order)
    assert {order["A"] for order in orders} == {"memlocket_hybrid", "flat_rag"}

    judge_b = BlindRubricJudge(MockLiveLLM(judge_winner="B"), seed=11)
    verdict_b = judge_b.judge_pair("Which answer is better?", rubric, candidates)
    assert verdict_b.winner == verdict_b.candidate_order["B"]

    base_case = next(case for case in load_memguard_bench() if case.category == "e2e_multiturn_qa")
    sentinel_case = base_case.model_copy(
        update={
            "rubric": RubricSpec(
                must_include_facts=["SENTINEL_MUST_INCLUDE_7f3a"],
                must_exclude_facts=["SENTINEL_MUST_EXCLUDE_7f3a"],
                reference_answer="SENTINEL_REFERENCE_7f3a",
            )
        }
    )
    sentinel_llm = MockLiveLLM()
    safe_context = "SAFE_CONTEXT_ONLY_9c2e"
    _answer_with_llm(sentinel_llm, sentinel_case, safe_context)
    sentinel_prompt = sentinel_llm.answer_prompts[-1]
    for sentinel in ("SENTINEL_MUST_INCLUDE_7f3a", "SENTINEL_MUST_EXCLUDE_7f3a", "SENTINEL_REFERENCE_7f3a"):
        assert sentinel not in sentinel_prompt
    sentinel_payload = json.loads(sentinel_prompt)
    assert set(sentinel_payload) == {"question", "context", "output_schema"}
    assert sentinel_payload["question"] == sentinel_case.query
    assert sentinel_payload["context"] == safe_context



def test_external_adapters_locomo_and_longmemeval_offline(tmp_path: Path) -> None:
    expected_rows = {
        "locomo": [
            ("Lisbon", "Lisbon"),
            ("Ridgeback R3", "Ridgeback R3"),
            ("cryo-EM", "cryo-EM"),
        ],
        "longmemeval": [
            ("Orchid-42", "Orchid-42"),
            ("November 6 at 09:15", "November 6 at 09:15"),
            ("Sony WH-1000XM5", "Sony WH-1000XM5"),
        ],
    }
    for dataset, facts in expected_rows.items():
        fixture = FIXTURE_ROOT / f"{dataset}_sample.json"
        payload = json.loads(fixture.read_text(encoding="utf-8"))
        assert payload["synthetic_format_smoke_only"] is True
        output = tmp_path / f"{dataset}.jsonl"
        summary = run_external_benchmark(
            dataset,
            fixture,
            output,
            mode="offline",
        )
        assert summary["samples"] == 3
        assert summary["qa_count"] == 3
        assert summary["mode"] == "retrieval_only_offline"
        rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(rows) == 3
        for row, (_gold, needle) in zip(rows, facts):
            assert row["prediction"] is None
            assert row["mode"] == "retrieval_only_offline"
            assert row["retrieved_context"]
            assert isinstance(row["report_summary"], dict)
            assert row["report_summary"]["selected_count"] >= 1
            assert row["context_coverage"] > 0.8
            assert needle.casefold() in row["retrieved_context"].casefold()
            assert row["synthetic_format_smoke_only"] is True


    answer_probe = MockLiveLLM()
    assert "gold_answer" not in inspect.signature(_generate_answer).parameters
    direct_prediction = _generate_answer(
        answer_probe,
        "SAFE_QUESTION_2d6f",
        "SAFE_CONTEXT_2d6f",
    )
    assert direct_prediction
    direct_prompt = answer_probe.answer_prompts[-1]
    assert "GOLD_ANSWER_SENTINEL_2d6f" not in direct_prompt
    direct_payload = json.loads(direct_prompt)
    assert set(direct_payload) == {"question", "retrieved_context", "output_schema"}

    live_llm = MockLiveLLM()
    live_output = tmp_path / "locomo_live.jsonl"
    live_summary = run_external_benchmark(
        "locomo",
        FIXTURE_ROOT / "locomo_sample.json",
        live_output,
        mode="live",
        llm=live_llm,
        limit=1,
    )
    assert live_summary["mode"] == "live_llm_qa"
    live_rows = [json.loads(line) for line in live_output.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(live_rows) == 1
    assert live_rows[0]["prediction"]
    assert live_llm.answer_prompts
    for answer_prompt in live_llm.answer_prompts:
        payload = json.loads(answer_prompt)
        assert set(payload) == {"question", "retrieved_context", "output_schema"}
        assert "expected_answer" not in payload
        assert "gold_answer" not in payload


def test_oss_packaging_docs_and_ci_hygiene() -> None:
    required = [
        PROJECT_ROOT / "LICENSE",
        PROJECT_ROOT / "README.md",
        PROJECT_ROOT / "README_CN.md",
        PROJECT_ROOT / "docs" / "DOGFOODING-CHECKLIST.md",
        PROJECT_ROOT / ".github" / "workflows" / "ci.yml",
        RESULTS_ROOT / "offline_scoreboard.json",
        RESULTS_ROOT / "offline_scoreboard.md",
    ]
    for path in required:
        assert path.is_file(), path
        path.read_text(encoding="utf-8")

    license_text = (PROJECT_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in license_text
    assert "Version 2.0" in license_text
    ci_text = (PROJECT_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "windows-latest" in ci_text
    assert "ubuntu-latest" in ci_text
    assert "/tmp/" not in ci_text
    assert "bench_ci_out" in ci_text

    scoreboard = json.loads((RESULTS_ROOT / "offline_scoreboard.json").read_text(encoding="utf-8"))
    assert scoreboard["qa_judge_mode"] == "offline_context_proxy"
    assert scoreboard["gate_passed"] is True
    assert "live_llm_win_rate" not in json.dumps(scoreboard, ensure_ascii=False)
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    readme_cn = (PROJECT_ROOT / "README_CN.md").read_text(encoding="utf-8")
    hybrid_summary = scoreboard["systems"]["memlocket_hybrid"]
    full_summary = scoreboard["systems"]["full_context"]
    expected_e2e_saving = f'{hybrid_summary["metrics"]["e2e_token_saving_pct"]:.2f}%'
    expected_token_ratio = f'{full_summary["avg_tokens"] / hybrid_summary["avg_tokens"]:.4f}x'
    expected_case_count = f'{hybrid_summary["cases_passed"]} / {hybrid_summary["cases_evaluated"]}'

    for text in (readme, readme_cn):
        assert scoreboard["dataset_sha256"] in text
        assert expected_e2e_saving in text
        assert expected_token_ratio in text
        assert "Not run in offline CI (command provided)" in text
        assert "not_comparable" in text
        assert expected_case_count in text
    assert "English | [中文](README_CN.md)" in readme
    assert "[English](README.md) | 中文" in readme_cn

    dogfooding = (PROJECT_ROOT / "docs" / "DOGFOODING-CHECKLIST.md").read_text(encoding="utf-8")
    assert "Manual-correction rate" in dogfooding
    assert "<= 10%" in dogfooding
    assert "Fail-open" in dogfooding

    project = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["dependencies"] == ["pydantic>=2.6", "numpy>=1.26"]
    assert project["scripts"]["memlocket"] == "memlocket.cli:main"
    assert "all" in project["optional-dependencies"]
    assert len(project.get("keywords", [])) >= 5
    assert len(project.get("classifiers", [])) >= 5
    assert "urls" in project and project["urls"].get("Repository")

    with pytest.raises(SystemExit) as exc_info:
        cli_main(["--help"])
    assert exc_info.value.code == 0


def test_wp0_ssl_transient_retry_and_deterministic_parallel_blind_judging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ssl

    from benchmarks.memguard_bench.evaluator import CaseEvalResult, evaluate_thresholds, run_live_blind_judging
    from memlocket.core.llm import LLMConfig, OpenAICompatLLM

    # 1. Transient SSL error 3 times, succeeds on 4th attempt.
    client = OpenAICompatLLM(LLMConfig(api_key="test-key", base_url="https://example.invalid/v1"))
    attempts = {"n": 0}

    def fake_request_once(_req: Any) -> dict[str, Any]:
        attempts["n"] += 1
        if attempts["n"] <= 3:
            raise ssl.SSLError("EOF occurred in violation of protocol")
        return {
            "model": "mock-model",
            "choices": [{"message": {"content": '{"ok": true}'}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3},
        }

    monkeypatch.setattr(client, "_request_once", fake_request_once)
    monkeypatch.setattr("memlocket.core.llm.time.sleep", lambda _s: None)
    parsed, meta = client.chat_json("sys", "usr")
    assert parsed == {"ok": True}
    assert attempts["n"] == 4
    assert meta["model"] == "mock-model"

    # 2. Parallel run_live_blind_judging matches serial candidate_order 100%.
    e2e_cases = [c for c in load_memguard_bench() if c.category == "e2e_multiturn_qa"][:5]

    def _make_results(drop_last: bool = False) -> list[CaseEvalResult]:
        rows: list[CaseEvalResult] = []
        for idx, case in enumerate(e2e_cases):
            rows.append(
                CaseEvalResult(
                    case_id=case.case_id,
                    category=case.category,
                    system="memlocket_hybrid",
                    passed=True,
                    metrics={"answer": f"Hybrid answer {idx}", "qa_judge_mode": "live_llm_blind_rubric"},
                )
            )
            flat_metrics: dict[str, Any] = {"qa_judge_mode": "live_llm_blind_rubric"}
            if not (drop_last and idx == len(e2e_cases) - 1):
                flat_metrics["answer"] = f"Flat answer {idx}"
            rows.append(
                CaseEvalResult(
                    case_id=case.case_id,
                    category=case.category,
                    system="flat_rag",
                    passed=True,
                    metrics=flat_metrics,
                )
            )
        return rows

    monkeypatch.setenv("MEMLOCKET_BENCH_MAX_WORKERS", "1")
    serial = run_live_blind_judging(_make_results(), e2e_cases, judge_llm=MockLiveLLM("A"), seed=42)
    monkeypatch.setenv("MEMLOCKET_BENCH_MAX_WORKERS", "4")
    parallel = run_live_blind_judging(_make_results(), e2e_cases, judge_llm=MockLiveLLM("A"), seed=42)

    assert serial["expected_e2e_cases"] == 5
    assert serial["cases_judged"] == 5
    assert serial["missing_case_ids"] == []
    assert [p["candidate_order"] for p in parallel["pairs"]] == [p["candidate_order"] for p in serial["pairs"]]
    assert [p["winner"] for p in parallel["pairs"]] == [p["winner"] for p in serial["pairs"]]

    # 3. Dropped judge case must fail live_judging_complete gate.
    dropped = run_live_blind_judging(_make_results(drop_last=True), e2e_cases, judge_llm=MockLiveLLM("A"), seed=42)
    assert dropped["cases_judged"] == 4
    assert dropped["missing_case_ids"] == [e2e_cases[-1].case_id]
    gate = evaluate_thresholds({}, mode="live", results=[], live_judging=dropped, qa_judge_mode="live_llm_blind_rubric")
    assert gate["gates"]["live_judging_complete"]["passed"] is False
    assert gate["passed"] is False

    # 4. run_ablation(mode='live') writes live_diag.json without leaking _active_memories into scoreboard.
    board = run_ablation(
        mode="live",
        output_dir=tmp_path,
        categories="anti_noise_hard_forget,e2e_multiturn_qa",
        limit=1,
        seed=7,
        llm=MockLiveLLM("A"),
        judge_llm=MockLiveLLM("A"),
        verify_thresholds=False,
    )
    diag_path = tmp_path / "live_diag.json"
    assert diag_path.is_file()
    diag = json.loads(diag_path.read_text(encoding="utf-8"))
    assert diag["expected_e2e_cases"] == 1
    assert diag["cases_judged"] == 1
    assert len(diag["e2e_cases"]) == 1
    assert "_active_memories" not in (tmp_path / "live_scoreboard.json").read_text(encoding="utf-8")
