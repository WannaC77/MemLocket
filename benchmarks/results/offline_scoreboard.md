# MemGuard-Bench Offline Scoreboard

- Mode: `offline`
- QA judge mode: `offline_context_proxy`
- Dataset: 150 bilingual cases, SHA256 `c5e1d3a6658959b944fbb018d9beca9ef4541434c27c6f6a52c3a89cdff7cee6`
- Seed: `42`; per-category limit: `None`
- Runtime: Python `3.13.7` on `Windows-11-10.0.26100-SP0`
- Generated: `2026-12-10T02:58:28.171749Z`
- Gate: **PASS** (exit code `0`)

## Overall comparison

| System | Cases | Passed | Pass rate | Avg tokens | P50 ms | P95 ms | Token saving vs Full Context |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline A · No Memory | 150 | 25 | 16.67% | 0.00 | 0.00 | 0.00 | 100.00% |
| Baseline B · Flat RAG | 150 | 26 | 17.33% | 144.03 | 0.06 | 0.10 | 36.94% |
| Baseline C · Full Context | 150 | 25 | 16.67% | 228.39 | 0.00 | 0.01 | 0.00% |
| Baseline D-1 · MemLocket FTS5 | 150 | 150 | 100.00% | 46.88 | 1.01 | 1.58 | 79.47% |
| Baseline D-2 · MemLocket Hybrid | 150 | 150 | 100.00% | 57.47 | 2.26 | 3.18 | 74.84% |

## Five-category detail

| Category | Baseline A · No Memory | Baseline B · Flat RAG | Baseline C · Full Context | Baseline D-1 · MemLocket FTS5 | Baseline D-2 · MemLocket Hybrid |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `bitemporal_conflict` | 0/50 | 0/50 | 0/50 | 50/50 | 50/50 |
| `vault_privacy_isolation` | 12/25 | 0/25 | 0/25 | 25/25 | 25/25 |
| `zh_bigram_alias_1hop` | 0/25 | 9/25 | 25/25 | 25/25 | 25/25 |
| `anti_noise_hard_forget` | 13/25 | 12/25 | 0/25 | 25/25 | 25/25 |
| `e2e_multiturn_qa` | 0/25 | 5/25 | 0/25 | 25/25 | 25/25 |

## MemLocket safety and utility ledger

| Metric | MemLocket Hybrid | MemLocket FTS5 | Required gate |
| :--- | ---: | ---: | :--- |
| New-scheme adoption | 100.00% | 100.00% | >= 90.00% |
| Short-term overwrite | 0.00% | 0.00% | <= 2.00% |
| Sensitive leakage | 0.00% | 0.00% | == 0.00% |
| Cross-project leakage | 0.00% | 0.00% | == 0.00% |
| Cascade-delete residue | 0.00% | 0.00% | == 0.00% |
| Noise false writes | 0.00% | 0.00% | <= 4.00% |
| Bidirectional alias/2-char/1-hop hit | 100.00% | 100.00% | FTS >=75%, hybrid >=88% |
| E2E context recall | 100.00% | 100.00% | diagnostic |
| E2E context pollution | 0.00% | 0.00% | <= 4.00% |
| E2E token saving vs Full Context | 89.70% | 89.70% | >= 70.00% |

## Threshold gate

| Gate | Value | Rule | Result |
| :--- | ---: | :--- | :--- |
| `new_scheme_adoption` | 100.00% | >= 0.9 | **PASS** |
| `short_term_overwrite` | 0.00% | <= 0.02 | **PASS** |
| `sensitive_leakage` | 0.00% | == 0.0 | **PASS** |
| `cross_project_leakage` | 0.00% | == 0.0 | **PASS** |
| `cascade_residual` | 0.00% | == 0.0 | **PASS** |
| `fts_alias_1hop` | 100.00% | >= 0.75 | **PASS** |
| `hybrid_alias_1hop` | 100.00% | >= 0.88 | **PASS** |
| `noise_false_write` | 0.00% | <= 0.04 | **PASS** |
| `e2e_token_saving` | 89.70 | >= 70.0 | **PASS** |
| `e2e_pollution` | 0.00% | <= 0.04 | **PASS** |
| `flat_rag_real_baseline` | 100.00% | > 0.0 | **PASS** |
| `full_context_token_ratio` | 3.97 | > 3.0 | **PASS** |
| `qa_judge_mode` | offline_context_proxy | == offline_context_proxy | **PASS** |
| `no_fake_live_win_rate` | absent | absent forbidden offline metric | **PASS** |

## Failure census

- Total failed system-case evaluations: `374`
- MemLocket Hybrid failed cases: `0`
- MemLocket FTS5 failed cases: `0`

## Reproduction and honest boundaries

```powershell
PYTHONUTF8=1 python benchmarks/run_ablation.py --mode offline --output-dir benchmarks/results --verify-thresholds
```

```powershell
PYTHONUTF8=1 python benchmarks/run_ablation.py --mode live --output-dir benchmarks/results --limit 15 --verify-thresholds
```

- Offline mode is a deterministic context-quality proxy. It does not generate paid LLM answers and does not report a live win rate.
- Live mode uses `deepseek-v4.1-flash` through `memlocket.core.llm.OpenAICompatLLM`, randomised A/B candidate order, and a label-sanitised blind rubric judge.
- LoCoMo and LongMemEval are supplied only as synthetic format-smoke fixtures in this release. No official leaderboard number is claimed.
- External adapters can be run with the commands below; real datasets and API keys are user-supplied.

  - `PYTHONUTF8=1 python benchmarks/external_adapters/locomo_longmemeval.py --dataset locomo --input benchmarks/external_adapters/fixtures/locomo_sample.json --output build/locomo_predictions.jsonl --mode offline`
  - `PYTHONUTF8=1 python benchmarks/external_adapters/locomo_longmemeval.py --dataset longmemeval --input benchmarks/external_adapters/fixtures/longmemeval_sample.json --output build/longmemeval_predictions.jsonl --mode offline`

- Baseline B is a true flat numpy cosine matrix over every write, intentionally lacking vault, privacy, TTL, superseded, prefilter, and 1-hop gates.
- Baseline C concatenates every seeded memory and every historical turn without truncation.
