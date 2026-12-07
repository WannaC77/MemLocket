"""LoCoMo / LongMemEval format adapters for MemLocket retrieval smoke tests.

These adapters accept the public conversation shapes used by
``mem0ai/memory-benchmarks`` and write a JSONL prediction file with
retrieval context, provenance summary, and honest mode markers. The bundled
fixtures are synthetic and are not official leaderboard data.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import unicodedata
from pathlib import Path
from typing import Any, Iterable, Literal

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from memlocket import MemLocket
from memlocket.core.llm import extract_json_loose
from memlocket.core.tokenizer import estimate_tokens
from memlocket.core.vector import Embedder

_EN_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{1,}")
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")
_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "at", "for", "with",
    "is", "are", "was", "were", "be", "been", "being", "what", "which", "who",
    "when", "where", "why", "how", "did", "does", "do", "has", "have", "had",
    "that", "this", "it", "as", "by", "from", "about", "into", "after", "before",
}


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text or "").casefold()).strip()


def _turn_text(turn: dict[str, Any]) -> str:
    speaker = turn.get("speaker") or turn.get("role") or turn.get("name") or ""
    content = turn.get("text") or turn.get("content") or turn.get("message") or ""
    if isinstance(content, list):
        content = " ".join(str(item) for item in content)
    content = str(content).strip()
    if not content:
        return ""
    return f"{speaker}: {content}" if speaker else content


def _turns_from_container(container: Any) -> list[str]:
    """Normalise a session container into a flat list of speaker/text turns."""
    if container is None:
        return []
    if isinstance(container, dict):
        if any(key in container for key in ("text", "content", "message")):
            text = _turn_text(container)
            return [text] if text else []
        for key in ("turns", "dialogue", "conversation", "messages", "history", "session"):
            if key in container:
                return _turns_from_container(container[key])
        # session_N keyed dictionaries are common in LoCoMo
        if any(str(key).startswith("session") for key in container):
            turns: list[str] = []
            for key in sorted(container, key=lambda item: str(item)):
                if str(key).startswith("session"):
                    turns.extend(_turns_from_container(container[key]))
            return turns
        return []
    if isinstance(container, list):
        turns: list[str] = []
        for item in container:
            if isinstance(item, dict) and any(key in item for key in ("session_id", "session", "turns", "dialogue", "conversation")):
                turns.extend(_turns_from_container(item))
            elif isinstance(item, list):
                turns.extend(_turns_from_container(item))
            else:
                text = _turn_text(item) if isinstance(item, dict) else str(item).strip()
                if text:
                    turns.append(text)
        return turns
    return []


def _session_groups(sample: dict[str, Any], *, longmemeval: bool = False) -> list[list[str]]:
    raw = sample.get("haystack_sessions") if longmemeval else None
    if raw is None:
        raw = sample.get("sessions") or sample.get("conversation") or sample.get("dialogue")
    if raw is None:
        raw = sample
    if isinstance(raw, dict) and any(str(key).startswith("session") for key in raw):
        groups = []
        for key in sorted(raw, key=lambda item: str(item)):
            if str(key).startswith("session"):
                turns = _turns_from_container(raw[key])
                if turns:
                    groups.append(turns)
        return groups
    if isinstance(raw, list) and raw and all(isinstance(item, list) for item in raw):
        return [_turns_from_container(item) for item in raw if _turns_from_container(item)]
    # A single session (list of turns) or a list of session-like objects
    if isinstance(raw, list):
        if raw and all(isinstance(item, dict) and any(key in item for key in ("session_id", "session", "turns", "dialogue", "conversation")) for item in raw):
            groups = []
            for item in raw:
                turns = _turns_from_container(item)
                if turns:
                    groups.append(turns)
            return groups
        turns = _turns_from_container(raw)
        return [turns] if turns else []
    turns = _turns_from_container(raw)
    return [turns] if turns else []


def _samples_from_payload(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        for key in ("samples", "data", "conversations", "questions"):
            if isinstance(payload.get(key), list):
                return [item for item in payload[key] if isinstance(item, dict)]
        # Some exports wrap a single sample under "sample" or provide one object.
        if isinstance(payload.get("sample"), dict):
            return [payload["sample"]]
        return [payload]
    raise ValueError("external dataset must be a JSON object/array of samples")


class LoCoMoAdapter:
    dataset_type = "locomo"

    def __init__(self, input_path: str | Path) -> None:
        self.input_path = Path(input_path)

    def load(self) -> list[dict[str, Any]]:
        payload = json.loads(self.input_path.read_text(encoding="utf-8"))
        synthetic = bool(payload.get("synthetic_format_smoke_only", False)) if isinstance(payload, dict) else False
        samples: list[dict[str, Any]] = []
        for index, raw in enumerate(_samples_from_payload(payload), 1):
            session_groups = _session_groups(raw)
            qa_rows = raw.get("qa") or raw.get("qas") or raw.get("questions") or []
            if isinstance(qa_rows, dict):
                qa_rows = [qa_rows]
            qas = []
            for q_index, qa in enumerate(qa_rows, 1):
                if not isinstance(qa, dict):
                    continue
                question = str(qa.get("question") or qa.get("query") or "").strip()
                answer = str(qa.get("answer") or qa.get("gold_answer") or "").strip()
                if not question:
                    continue
                qas.append(
                    {
                        "question_id": str(qa.get("question_id") or f"{raw.get('sample_id', index)}-q{q_index}"),
                        "question": question,
                        "answer": answer,
                        "category": qa.get("category"),
                    }
                )
            samples.append(
                {
                    "sample_id": str(raw.get("sample_id") or raw.get("id") or f"locomo-{index:03d}"),
                    "sessions": session_groups,
                    "qas": qas,
                    "synthetic_format_smoke_only": synthetic,
                }
            )
        return samples


class LongMemEvalAdapter:
    dataset_type = "longmemeval"

    def __init__(self, input_path: str | Path) -> None:
        self.input_path = Path(input_path)

    def load(self) -> list[dict[str, Any]]:
        payload = json.loads(self.input_path.read_text(encoding="utf-8"))
        synthetic = bool(payload.get("synthetic_format_smoke_only", False)) if isinstance(payload, dict) else False
        samples: list[dict[str, Any]] = []
        for index, raw in enumerate(_samples_from_payload(payload), 1):
            question = str(raw.get("question") or raw.get("query") or "").strip()
            if not question:
                continue
            qa = {
                "question_id": str(raw.get("question_id") or raw.get("id") or f"longmemeval-{index:03d}"),
                "question": question,
                "answer": str(raw.get("answer") or raw.get("gold_answer") or "").strip(),
                "question_type": raw.get("question_type") or raw.get("category"),
            }
            samples.append(
                {
                    "sample_id": str(raw.get("sample_id") or qa["question_id"]),
                    "sessions": _session_groups(raw, longmemeval=True),
                    "qas": [qa],
                    "synthetic_format_smoke_only": synthetic,
                }
            )
        return samples


def load_external_dataset(dataset_type: str, input_path: str | Path) -> list[dict[str, Any]]:
    dataset_type = dataset_type.lower().strip()
    if dataset_type == "locomo":
        return LoCoMoAdapter(input_path).load()
    if dataset_type == "longmemeval":
        return LongMemEvalAdapter(input_path).load()
    raise ValueError("dataset_type must be 'locomo' or 'longmemeval'")


def _keyword_tokens(text: str) -> list[str]:
    tokens: list[str] = []
    for match in _EN_WORD_RE.finditer(text):
        token = match.group(0).casefold().strip(".-")
        if len(token) >= 2 and token not in _STOPWORDS:
            tokens.append(token)
    for match in _CJK_RE.finditer(text):
        segment = match.group(0)
        if len(segment) == 1:
            tokens.append(segment)
        else:
            tokens.extend(segment[i:i + 2] for i in range(len(segment) - 1))
    return list(dict.fromkeys(tokens))


def context_coverage(gold_answer: str, context: str) -> float:
    """Normalised keyword/phrase coverage for retrieval-only diagnosis."""
    gold = _normalise(gold_answer)
    haystack = _normalise(context)
    if not gold:
        return 0.0
    if gold in haystack:
        return 1.0
    tokens = _keyword_tokens(gold)
    if not tokens:
        return 0.0
    covered = sum(1 for token in tokens if token in haystack)
    return round(covered / len(tokens), 6)


def _make_vault_id(sample_id: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9_.-]+", "-", sample_id).strip("-") or "sample"
    return f"external/{safe}"


def _generate_answer(llm: Any, question: str, context: str) -> str:
    prompt = json.dumps(
        {
            "question": question,
            "retrieved_context": context,
            "output_schema": {"answer": "short answer grounded in retrieved context"},
        },
        ensure_ascii=False,
        indent=2,
    )
    raw, _meta = llm.chat_json(
        "Answer the question using only the retrieved context. Return strict JSON with an answer field.",
        prompt,
        max_tokens=512,
    )
    data = raw if isinstance(raw, dict) else extract_json_loose(raw)
    if isinstance(data, dict) and data.get("answer"):
        return str(data["answer"]).strip()
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    raise ValueError("external live answer was empty")


def run_external_benchmark(
    dataset_type: str,
    input_path: str | Path,
    output_jsonl: str | Path,
    mode: Literal["offline", "live"] = "offline",
    llm: Any | None = None,
    embedder: Embedder | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Load history, write it to isolated MemLocket DBs, and export predictions.

    Offline mode is retrieval-only: ``prediction`` is explicitly ``None`` and
    ``mode`` is exactly ``retrieval_only_offline``. No official QA score is
    inferred from the diagnostic coverage field.
    """
    mode = mode.lower()  # type: ignore[assignment]
    if mode not in {"offline", "live"}:
        raise ValueError("mode must be offline or live")
    if mode == "live" and llm is None:
        raise ValueError("live external evaluation requires an injected LLM")
    samples = load_external_dataset(dataset_type, input_path)
    if limit is not None:
        samples = samples[: max(0, int(limit))]
    output_path = Path(output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    coverage_values: list[float] = []
    qa_count = 0
    session_count = 0
    with output_path.open("w", encoding="utf-8", newline="\n") as stream:
        for sample in samples:
            with tempfile.TemporaryDirectory(prefix="memlocket-external-") as temp_dir:
                db_path = Path(temp_dir) / "external.db"
                sdk = MemLocket(db_path, embedder=embedder)
                vault_id = _make_vault_id(sample["sample_id"])
                try:
                    sdk.create_vault(vault_id)
                    for session_index, turns in enumerate(sample["sessions"], 1):
                        session_id = f"{sample['sample_id']}-s{session_index}"
                        session_count += 1
                        for turn_index, turn in enumerate(turns):
                            if mode == "offline":
                                sdk.add(
                                    content=turn,
                                    vault_id=vault_id,
                                    memory_type="episodic",
                                    source_session=session_id,
                                    source_msg_id=f"m{turn_index}",
                                )
                            else:
                                sdk.ingest_turn(
                                    user_text=turn,
                                    vault_id=vault_id,
                                    session_id=session_id,
                                    source_msg_id=f"m{turn_index}",
                                    llm=llm,
                                )
                    for qa in sample["qas"]:
                        qa_count += 1
                        pack = sdk.pack(qa["question"], vault_id=vault_id)
                        context = pack.rendered_context
                        coverage = context_coverage(qa["answer"], context)
                        coverage_values.append(coverage)
                        prediction = _generate_answer(llm, qa["question"], context) if mode == "live" else None
                        entry = {
                            "sample_id": sample["sample_id"],
                            "question_id": qa["question_id"],
                            "question": qa["question"],
                            "gold_answer": qa["answer"],
                            "retrieved_context": context,
                            "prediction": prediction,
                            "mode": "retrieval_only_offline" if mode == "offline" else "live_llm_qa",
                            "latency_ms": float(pack.report.latency_ms),
                            "tokens_used": int(pack.report.tokens_used.get("total", estimate_tokens(context))),
                            "report_summary": {
                                "vault": vault_id,
                                "pack_mode": pack.report.mode,
                                "selected_count": len(pack.report.selected),
                                "excluded_count": len(pack.report.excluded),
                                "excluded_reasons": sorted({trace.reason for trace in pack.report.excluded}),
                                "tokens_used": dict(pack.report.tokens_used),
                            },
                            "context_coverage": coverage,
                            "coverage_note": "Retrieval diagnostic only; not an end-to-end QA score.",
                            "synthetic_format_smoke_only": bool(sample.get("synthetic_format_smoke_only", False)),
                        }
                        stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
                finally:
                    sdk.close()
    return {
        "dataset_type": dataset_type,
        "input_path": str(Path(input_path)),
        "output_jsonl": str(output_path),
        "mode": "retrieval_only_offline" if mode == "offline" else "live_llm_qa",
        "samples": len(samples),
        "sessions": session_count,
        "qa_count": qa_count,
        "avg_context_coverage": round(sum(coverage_values) / len(coverage_values), 6) if coverage_values else 0.0,
        "min_context_coverage": round(min(coverage_values), 6) if coverage_values else 0.0,
        "synthetic_format_smoke_only": all(bool(sample.get("synthetic_format_smoke_only", False)) for sample in samples),
        "note": "Retrieval-only diagnosis; official LoCoMo/LongMemEval QA scoring is not run offline.",
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run LoCoMo or LongMemEval retrieval smoke tests through MemLocket.")
    parser.add_argument("--dataset", required=True, choices=["locomo", "longmemeval"])
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--mode", choices=["offline", "live"], default="offline")
    parser.add_argument("--limit", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    llm = None
    try:
        if args.mode == "live":
            from memlocket.core.llm import OpenAICompatLLM

            llm = OpenAICompatLLM()
            if not getattr(llm.config, "api_key", ""):
                raise RuntimeError("Live mode needs MEMLOCKET_LLM_API_KEY or DEEPSEEK_API_KEY")
        summary = run_external_benchmark(
            args.dataset,
            args.input,
            args.output,
            mode=args.mode,
            llm=llm,
            limit=args.limit,
        )
    except Exception as exc:
        print(f"External benchmark error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
