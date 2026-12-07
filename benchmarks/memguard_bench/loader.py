"""UTF-8 JSONL loader and integrity/quality reporting for MemGuard-Bench."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pydantic import ValidationError

from benchmarks.memguard_bench.schema import (
    BenchCase,
    DatasetQualityError,
    validate_dataset_quality,
)

CATEGORY_FILES: dict[str, str] = {
    "bitemporal_conflict": "cases_01_bitemporal.jsonl",
    "vault_privacy_isolation": "cases_02_vault_privacy.jsonl",
    "zh_bigram_alias_1hop": "cases_03_zh_alias_1hop.jsonl",
    "anti_noise_hard_forget": "cases_04_noise_forget.jsonl",
    "e2e_multiturn_qa": "cases_05_e2e_qa.jsonl",
}
DEFAULT_BENCH_DIR = Path(__file__).resolve().parent


class DatasetIntegrityError(ValueError):
    """Raised when a JSONL row is malformed or required files are absent."""


def _load_jsonl(path: Path) -> list[BenchCase]:
    cases: list[BenchCase] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise DatasetIntegrityError(f"{path.name} is not valid UTF-8: {exc}") from exc
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
            cases.append(BenchCase.model_validate(raw))
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            raise DatasetIntegrityError(f"{path.name}:{line_number}: {type(exc).__name__}: {exc}") from exc
    return cases


def load_memguard_bench(bench_dir: str | Path | None = None, *, enforce_quality: bool = True) -> list[BenchCase]:
    """Load all five UTF-8 category files and enforce the dataset hard gates.

    A single ``dataset.jsonl`` is accepted as an alternative layout, but the five
    category files are the canonical, review-friendly distribution.
    """
    root = Path(bench_dir) if bench_dir is not None else DEFAULT_BENCH_DIR
    if not root.exists() or not root.is_dir():
        raise DatasetIntegrityError(f"benchmark directory does not exist: {root}")
    combined = root / "dataset.jsonl"
    if combined.exists():
        cases = _load_jsonl(combined)
    else:
        missing = [filename for filename in CATEGORY_FILES.values() if not (root / filename).is_file()]
        if missing:
            raise DatasetIntegrityError(f"missing MemGuard-Bench files in {root}: {missing}")
        cases = []
        for filename in CATEGORY_FILES.values():
            cases.extend(_load_jsonl(root / filename))
    if enforce_quality:
        validate_dataset_quality(cases)
    return cases


def dataset_sha256(bench_dir: str | Path | None = None) -> str:
    """Hash canonical files by relative name + bytes so reruns are reproducible."""
    root = Path(bench_dir) if bench_dir is not None else DEFAULT_BENCH_DIR
    digest = hashlib.sha256()
    candidates: list[Path]
    combined = root / "dataset.jsonl"
    if combined.exists():
        candidates = [combined]
    else:
        candidates = [root / filename for filename in sorted(CATEGORY_FILES.values())]
    for path in candidates:
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def dataset_summary(bench_dir: str | Path | None = None) -> dict:
    """Convenience JSON-safe summary used by scoreboard/report writers."""
    cases = load_memguard_bench(bench_dir=bench_dir)
    quality = validate_dataset_quality(cases)
    return {"sha256": dataset_sha256(bench_dir), "quality": quality}


__all__ = [
    "CATEGORY_FILES",
    "DEFAULT_BENCH_DIR",
    "DatasetIntegrityError",
    "DatasetQualityError",
    "dataset_sha256",
    "dataset_summary",
    "load_memguard_bench",
    "validate_dataset_quality",
]
