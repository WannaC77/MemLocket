"""Compare two MemGuard-Bench live scoreboard runs (read-only)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def _load(path_str: str) -> dict[str, Any]:
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


def _gate_value(board: dict[str, Any], name: str) -> Any:
    thresholds = board.get("thresholds")
    if isinstance(thresholds, dict):
        gates = thresholds.get("gates")
        if isinstance(gates, dict):
            entry = gates.get(name)
            if isinstance(entry, dict):
                return entry.get("value")
    if isinstance(thresholds, list):
        for entry in thresholds:
            if isinstance(entry, dict) and (entry.get("gate") == name or entry.get("name") == name):
                return entry.get("value")
    return None


def _pull(board: dict[str, Any]) -> dict[str, Any]:
    live_judging = board.get("live_judging") or {}
    return {
        "noise_false_write": _gate_value(board, "noise_false_write"),
        "e2e_pollution": _gate_value(board, "e2e_pollution"),
        "e2e_token_saving": _gate_value(board, "e2e_token_saving"),
        "full_context_token_ratio": _gate_value(board, "full_context_token_ratio"),
        "live_win_rate": _gate_value(board, "live_win_rate"),
        "live_hallucination": _gate_value(board, "live_hallucination"),
        "cases_judged": live_judging.get("cases_judged"),
        "wins": live_judging.get("wins"),
        "losses": live_judging.get("losses"),
        "ties": live_judging.get("ties"),
        "llm_calls": live_judging.get("llm_calls"),
        "prompt_tokens": live_judging.get("prompt_tokens"),
        "completion_tokens": live_judging.get("completion_tokens"),
        "gate_passed": board.get("gate_passed"),
        "exit": board.get("gate_exit_code"),
        "ts": board.get("timestamp_utc"),
    }


def _fmt(val: Any, kind: str) -> str:
    if val is None or not isinstance(val, (int, float)):
        return "n/a"
    if kind == "rate":
        return f"{val * 100:.2f}%"
    if kind == "pct":
        return f"{val:.2f}%"
    if kind == "ratio":
        return f"{val:.2f}x"
    return str(val)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print("Usage: python benchmarks/compare_rounds.py <prev_scoreboard.json> <curr_scoreboard.json>", file=sys.stderr)
        return 2
    prev = _pull(_load(args[0]))
    cur = _pull(_load(args[1]))

    rows = [
        ("噪音误写 noise_false_write", "noise_false_write", "rate", True),
        ("E2E 上下文污染 e2e_pollution", "e2e_pollution", "rate", True),
        ("E2E Token 节省 e2e_token_saving", "e2e_token_saving", "pct", False),
        ("全量上下文压缩比 full_context_ratio", "full_context_token_ratio", "ratio", False),
        ("Live 盲审胜率 live_win_rate", "live_win_rate", "rate", False),
        ("Live 幻觉率 live_hallucination", "live_hallucination", "rate", True),
    ]

    print(f"{'指标':<36}{'上一轮':>10}{'本轮':>10}{'变化':>12}   方向")
    print("-" * 82)
    for label, key, kind, lower_better in rows:
        a, b = prev.get(key), cur.get(key)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            diff = (b - a) * 100.0 if kind == "rate" else (b - a)
            unit = "pp" if kind in {"rate", "pct"} else "x"
            arrow = "↓" if diff < 0 else ("↑" if diff > 0 else "=")
            good = (diff < 0) if lower_better else (diff > 0)
            verdict = "改善" if (good and diff != 0) else ("恶化" if diff != 0 else "持平")
            delta_str = f"{arrow}{abs(diff):.2f}{unit}"
            print(f"{label:<36}{_fmt(a, kind):>10}{_fmt(b, kind):>10}{delta_str:>12}   {verdict}")
        else:
            print(f"{label:<36}{_fmt(a, kind):>10}{_fmt(b, kind):>10}{'-':>12}   -")

    prev_wlt = f"{prev.get('wins')}/{prev.get('losses')}/{prev.get('ties')}"
    cur_wlt = f"{cur.get('wins')}/{cur.get('losses')}/{cur.get('ties')}"
    prev_tok = f"{prev.get('prompt_tokens')}/{prev.get('completion_tokens')}"
    cur_tok = f"{cur.get('prompt_tokens')}/{cur.get('completion_tokens')}"
    print()
    print(f"{'判定用例数':<36}{str(prev.get('cases_judged')):>10}{str(cur.get('cases_judged')):>10}")
    print(f"{'胜/负/平':<36}{prev_wlt:>10}{cur_wlt:>10}")
    print(f"{'LLM 调用次数':<36}{str(prev.get('llm_calls')):>10}{str(cur.get('llm_calls')):>10}")
    print(f"{'prompt / completion tokens':<36}{prev_tok:>10}{cur_tok:>10}")
    print(f"{'gate 是否通过':<36}{str(prev.get('gate_passed')):>10}{str(cur.get('gate_passed')):>10}")
    print(f"{'时间戳':<36}{str(prev.get('ts'))[:19]:>20} -> {str(cur.get('ts'))[:19]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
