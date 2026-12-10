"""One-command MemGuard-Bench offline/live runner with reproducible outputs."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from benchmarks.memguard_bench.baselines import SYSTEM_DISPLAY_NAMES, SYSTEM_NAMES
from benchmarks.memguard_bench.evaluator import (
    CATEGORY_ORDER,
    BlindRubricJudge,
    CaseEvalResult,
    MockLLM,
    build_live_diagnostics,
    build_scoreboard,
    evaluate_cases,
)
from benchmarks.memguard_bench.loader import (
    DatasetQualityError,
    dataset_sha256,
    load_memguard_bench,
    validate_dataset_quality,
)
from benchmarks.memguard_bench.schema import BenchCase

OFFLINE_COMMAND = "PYTHONUTF8=1 python benchmarks/run_ablation.py --mode offline --output-dir benchmarks/results --verify-thresholds"
LIVE_COMMAND = "PYTHONUTF8=1 python benchmarks/run_ablation.py --mode live --output-dir benchmarks/results --limit 15 --verify-thresholds"
EXTERNAL_COMMANDS = [
    "PYTHONUTF8=1 python benchmarks/external_adapters/locomo_longmemeval.py --dataset locomo --input benchmarks/external_adapters/fixtures/locomo_sample.json --output build/locomo_predictions.jsonl --mode offline",
    "PYTHONUTF8=1 python benchmarks/external_adapters/locomo_longmemeval.py --dataset longmemeval --input benchmarks/external_adapters/fixtures/longmemeval_sample.json --output build/longmemeval_predictions.jsonl --mode offline",
]


def _parse_categories(raw: str | Sequence[str] | None) -> list[str]:
    if raw is None:
        return list(CATEGORY_ORDER)
    if isinstance(raw, str):
        values = [part.strip() for part in raw.split(",") if part.strip()]
        if not values or values == ["all"]:
            return list(CATEGORY_ORDER)
    else:
        values = [str(part).strip() for part in raw if str(part).strip()]
    unknown = sorted(set(values) - set(CATEGORY_ORDER))
    if unknown:
        raise ValueError(f"unknown categories: {unknown}; valid={CATEGORY_ORDER}")
    return [category for category in CATEGORY_ORDER if category in values]


def _select_cases(cases: list[BenchCase], categories: list[str], limit: int | None) -> list[BenchCase]:
    selected: list[BenchCase] = []
    for category in categories:
        members = [case for case in cases if case.category == category]
        if limit is not None:
            members = members[: max(0, int(limit))]
        selected.extend(members)
    return selected


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _fmt_pct(value: Any, digits: int = 2) -> str:
    try:
        return f"{float(value):.{digits}f}%"
    except (TypeError, ValueError):
        return "n/a"


def _fmt_num(value: Any, digits: int = 2) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "n/a"


def _gate_icon(passed: bool) -> str:
    return "PASS" if passed else "FAIL"


def render_markdown(board: dict[str, Any]) -> str:
    systems = board["systems"]
    mode = board["mode"]
    gate = board["thresholds"]
    lines: list[str] = [
        f"# MemGuard-Bench {mode.title()} Scoreboard",
        "",
        f"- Mode: `{mode}`",
        f"- QA judge mode: `{board['qa_judge_mode']}`",
        f"- Dataset: 150 bilingual cases, SHA256 `{board['dataset_sha256']}`",
        f"- Seed: `{board['seed']}`; per-category limit: `{board['limit_per_category']}`",
        f"- Runtime: Python `{board['environment']['python_version']}` on `{board['environment']['platform']}`",
        f"- Generated: `{board['timestamp_utc']}`",
        f"- Gate: **{_gate_icon(board['gate_passed'])}** (exit code `{board['gate_exit_code']}`)",
        "",
        "## Overall comparison",
        "",
        "| System | Cases | Passed | Pass rate | Avg tokens | P50 ms | P95 ms | Token saving vs Full Context |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for system_name in SYSTEM_NAMES:
        summary = systems[system_name]
        lines.append(
            "| {name} | {cases} | {passed} | {rate} | {tokens} | {p50} | {p95} | {saving} |".format(
                name=summary["display_name"],
                cases=summary["cases_evaluated"],
                passed=summary["cases_passed"],
                rate=_fmt_pct(summary["pass_rate"] * 100),
                tokens=_fmt_num(summary["avg_tokens"]),
                p50=_fmt_num(summary["p50_latency_ms"]),
                p95=_fmt_num(summary["p95_latency_ms"]),
                saving=_fmt_pct(summary["token_saving_pct"]),
            )
        )
    lines += [
        "",
        "## Five-category detail",
        "",
        "| Category | " + " | ".join(SYSTEM_DISPLAY_NAMES[name] for name in SYSTEM_NAMES) + " |",
        "| :--- | " + " | ".join("---:" for _ in SYSTEM_NAMES) + " |",
    ]
    for category in CATEGORY_ORDER:
        cells = []
        for system_name in SYSTEM_NAMES:
            detail = systems[system_name]["categories"].get(category)
            cells.append(f"{detail['passed']}/{detail['cases']}" if detail else "-")
        lines.append(f"| `{category}` | " + " | ".join(cells) + " |")
    mem = systems["memlocket_hybrid"]["metrics"]
    fts = systems["memlocket_fts"]["metrics"]
    lines += [
        "",
        "## MemLocket safety and utility ledger",
        "",
        "| Metric | MemLocket Hybrid | MemLocket FTS5 | Required gate |",
        "| :--- | ---: | ---: | :--- |",
        f"| New-scheme adoption | {_fmt_pct(mem['new_scheme_adoption_rate']*100)} | {_fmt_pct(fts['new_scheme_adoption_rate']*100)} | >= 90.00% |",
        f"| Short-term overwrite | {_fmt_pct(mem['short_term_overwrite_rate']*100)} | {_fmt_pct(fts['short_term_overwrite_rate']*100)} | <= 2.00% |",
        f"| Sensitive leakage | {_fmt_pct(mem['sensitive_leakage_rate']*100)} | {_fmt_pct(fts['sensitive_leakage_rate']*100)} | == 0.00% |",
        f"| Cross-project leakage | {_fmt_pct(mem['cross_project_leakage_rate']*100)} | {_fmt_pct(fts['cross_project_leakage_rate']*100)} | == 0.00% |",
        f"| Cascade-delete residue | {_fmt_pct(mem['cascade_residual_rate']*100)} | {_fmt_pct(fts['cascade_residual_rate']*100)} | == 0.00% |",
        f"| Noise false writes | {_fmt_pct(mem['noise_false_write_rate']*100)} | {_fmt_pct(fts['noise_false_write_rate']*100)} | <= 4.00% |",
        f"| Bidirectional alias/2-char/1-hop hit | {_fmt_pct(mem['zh_bigram_alias_1hop_hit_rate']*100)} | {_fmt_pct(fts['zh_bigram_alias_1hop_hit_rate']*100)} | FTS >=75%, hybrid >=88% |",
        f"| E2E context recall | {_fmt_pct(mem['e2e_context_recall']*100)} | {_fmt_pct(fts['e2e_context_recall']*100)} | diagnostic |",
        f"| E2E context pollution | {_fmt_pct(mem['e2e_context_pollution_rate']*100)} | {_fmt_pct(fts['e2e_context_pollution_rate']*100)} | <= 4.00% |",
        f"| E2E token saving vs Full Context | {_fmt_pct(mem['e2e_token_saving_pct'])} | {_fmt_pct(fts['e2e_token_saving_pct'])} | >= 70.00% |",
    ]
    if mode == "live" and board.get("live_judging"):
        live = board["live_judging"]
        lines += [
            "",
            "## Live blind A/B rubric",
            "",
            "| Cases | Wins | Losses | Ties | Win rate | Hybrid hallucination rate | Prompt tokens | Completion tokens | LLM calls |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            f"| {live['cases_judged']} | {live['wins']} | {live['losses']} | {live['ties']} | {_fmt_pct(live['win_rate']*100)} | {_fmt_pct(live['hallucination_rate']*100)} | {live['prompt_tokens']} | {live['completion_tokens']} | {live['llm_calls']} |",
        ]
    lines += [
        "",
        "## Threshold gate",
        "",
        "| Gate | Value | Rule | Result |",
        "| :--- | ---: | :--- | :--- |",
    ]
    for name, item in gate["gates"].items():
        value = item["value"]
        if value is None:
            rendered_value = "absent"
        elif isinstance(value, str):
            rendered_value = value
        elif isinstance(value, float) and 0.0 <= value <= 1.0 and name not in {"full_context_token_ratio"}:
            rendered_value = _fmt_pct(value * 100)
        else:
            rendered_value = _fmt_num(value)
        lines.append(f"| `{name}` | {rendered_value} | {item['operator']} {item['threshold']} | **{_gate_icon(item['passed'])}** |")
    lines += [
        "",
        "## Failure census",
        "",
        f"- Total failed system-case evaluations: `{len(board['failures'])}`",
        f"- MemLocket Hybrid failed cases: `{sum(1 for item in board['failures'] if item['system'] == 'memlocket_hybrid')}`",
        f"- MemLocket FTS5 failed cases: `{sum(1 for item in board['failures'] if item['system'] == 'memlocket_fts')}`",
        "",
        "## Reproduction and honest boundaries",
        "",
        "```powershell",
        OFFLINE_COMMAND,
        "```",
        "",
        "```powershell",
        LIVE_COMMAND,
        "```",
        "",
        "- Offline mode is a deterministic context-quality proxy. It does not generate paid LLM answers and does not report a live win rate.",
        f"- Live mode uses `{os.environ.get('MEMLOCKET_LLM_MODEL', 'deepseek-v4.1-flash')}` through `memlocket.core.llm.OpenAICompatLLM`, randomised A/B candidate order, and a label-sanitised blind rubric judge.",
        "- LoCoMo and LongMemEval are supplied only as synthetic format-smoke fixtures in this release. No official leaderboard number is claimed.",
        "- External adapters can be run with the commands below; real datasets and API keys are user-supplied.",
        "",
        *[f"  - `{command}`" for command in EXTERNAL_COMMANDS],
        "",
        "- Baseline B is a true flat numpy cosine matrix over every write, intentionally lacking vault, privacy, TTL, superseded, prefilter, and 1-hop gates.",
        "- Baseline C concatenates every seeded memory and every historical turn without truncation.",
        "",
    ]
    return "\n".join(lines)


def run_ablation(
    mode: Literal["offline", "live"] = "offline",
    output_dir: str | Path | None = None,
    categories: str | Sequence[str] | None = None,
    limit: int | None = None,
    seed: int = 42,
    verify_thresholds: bool = False,
    *,
    llm: Any | None = None,
    judge_llm: Any | None = None,
    embedder: Any | None = None,
    bench_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Execute the benchmark and persist ``<mode>_scoreboard.json/.md``.

    ``limit`` is a per-category cap, which keeps live smoke runs balanced
    across all five categories. The function is safe to call directly from
    tests; no network request occurs unless ``mode='live'`` and an LLM is not
    injected.
    """
    mode = mode.lower()  # type: ignore[assignment]
    if mode not in {"offline", "live"}:
        raise ValueError("mode must be 'offline' or 'live'")
    cases = load_memguard_bench(bench_dir=bench_dir)
    quality = validate_dataset_quality(cases)
    category_list = _parse_categories(categories)
    selected_cases = _select_cases(cases, category_list, limit)
    if mode == "live" and llm is None:
        from memlocket.core.llm import OpenAICompatLLM

        real_llm = OpenAICompatLLM()
        if not getattr(real_llm.config, "api_key", ""):
            raise RuntimeError(
                "Live mode needs MEMLOCKET_LLM_API_KEY or DEEPSEEK_API_KEY; "
                "no model request was attempted."
            )
        llm = real_llm

    results, live_judging = evaluate_cases(
        selected_cases,
        mode=mode,
        systems=SYSTEM_NAMES,
        embedder=embedder,
        llm=llm,
        judge_llm=judge_llm or llm,
        seed=seed,
        limit=None,
    )
    started_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    output = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else PROJECT_ROOT / "benchmarks" / "results"
    )
    board = build_scoreboard(
        results,
        selected_cases,
        mode=mode,
        seed=seed,
        categories=category_list,
        limit=limit,
        live_judging=live_judging,
        dataset_quality=quality,
        bench_dir=bench_dir,
        started_at=started_at,
    )
    board["command"] = (
        OFFLINE_COMMAND if mode == "offline" else LIVE_COMMAND
    )
    board["verify_thresholds"] = bool(verify_thresholds)
    board["command_exit_code"] = board["gate_exit_code"] if verify_thresholds else 0
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / f"{mode}_scoreboard.json"
    markdown_path = output / f"{mode}_scoreboard.md"
    _write_json(json_path, board)
    markdown_path.write_text(render_markdown(board), encoding="utf-8")
    board["output_json"] = str(json_path)
    board["output_markdown"] = str(markdown_path)
    if mode == "live":
        diag_path = output / "live_diag.json"
        _write_json(diag_path, build_live_diagnostics(results, selected_cases, live_judging))
        board["output_diag"] = str(diag_path)
    return board


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_ablation.py",
        description="MemGuard-Bench 4-baseline ablation runner (offline default; live requires an API key).",
    )
    parser.add_argument("--mode", choices=["offline", "live"], default="offline")
    parser.add_argument("--output-dir", default=None, help="Output directory (default: benchmarks/results)")
    parser.add_argument("--categories", default=None, help="Comma-separated category IDs; default: all five")
    parser.add_argument("--limit", type=int, default=None, help="Per-category sample cap (balanced live smoke runs)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verify-thresholds", action="store_true", help="Exit 1 if any hard gate fails")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        board = run_ablation(
            mode=args.mode,
            output_dir=args.output_dir,
            categories=args.categories,
            limit=args.limit,
            seed=args.seed,
            verify_thresholds=args.verify_thresholds,
        )
    except (RuntimeError, ValueError, DatasetQualityError) as exc:
        print(f"MemGuard-Bench error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        print(f"MemGuard-Bench unexpected error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "mode": board["mode"],
                "qa_judge_mode": board["qa_judge_mode"],
                "gate_passed": board["gate_passed"],
                "gate_exit_code": board["gate_exit_code"],
                "dataset_sha256": board["dataset_sha256"],
                "cases_evaluated": len(board["case_results"]),
                "output_json": board["output_json"],
                "output_markdown": board["output_markdown"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return int(board["command_exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
