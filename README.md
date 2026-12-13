# MemLocket

**English | [中文](README_CN.md)**

> **Local-first, Vault-isolated, auditable memory for every AI agent.**
> One SQLite source of truth. Zero-C-extension Chinese FTS5. A privacy iron gate. A glass-box context report. Honest adapters for the whole agent ecosystem.

MemLocket is a small embedded memory engine for coding agents, desktop LLM clients, MCP tools, and Python workflows. It keeps durable facts and preferences in a single SQLite database, writes temporary state through guarded TTL paths, and returns a `ContextPackReport` explaining every selected and excluded memory.

## Why MemLocket

- **Single-file SQLite WAL source of truth** — normalized memories, entities, links, FTS5, and audit logs; no server or Docker dependency.
- **Zero-C-extension Chinese FTS5** — deterministic CJK bigrams plus English/code-identifier tokens, with optional `jieba` as a plugin rather than a hard dependency.
- **Vault Privacy Iron Gate** — hierarchical `shared` / `work` / `life` / `work/<project>` namespaces; `sensitive` content is readable only in an exact, non-mixed primary vault.
- **Glass-box `ContextPackReport`** — row-level inclusion and exclusion reasons: RRF ranks, decay, token budgets, privacy/vault blocks, supersession, TTL expiry, 1-hop expansion, and `degraded_reason` whenever vector search degrades or requires rebuild.
- **Fail-open universal adapters** — Local Proxy, Lifecycle Hooks, MCP, Python SDK, and REST keep the upstream agent usable when memory fails.
- **Guarded two-stage ingestion** — local prefilter, bounded conflict recall, strict Pydantic plan validation, and code-level guards for durability (`decision` / `ephemeral` / `background` with deterministic `IGNORED_BACKGROUND_NOTE` blocking), pinned rules, TTL state, confidence, and privacy mixing.

## Architecture

```mermaid
flowchart TB
    subgraph Agents["Agent surfaces"]
        A1["Desktop / OpenAI & Anthropic clients"]
        A2["Coding agents with lifecycle hooks"]
        A3["MCP-native IDEs and desktop apps"]
        A4["Python / LangGraph / scripts"]
    end

    subgraph Adapters["Four honest adapter layers"]
        AD1["Local OpenAI / Anthropic Proxy"]
        AD2["Lifecycle Hooks CLI"]
        AD3["Standard MCP Server"]
        AD4["Python SDK & REST API"]
    end

    subgraph Core["MemLocket Core"]
        C1["Vault Router & Privacy Iron Gate"]
        C2["L0 + L1 Hybrid RRF Retriever"]
        C3["Two-stage Ingest & Bi-temporal Conflict Engine"]
        C4["Governance / Audit / Export / Hard Forget"]
    end

    subgraph Store["Local source of truth"]
        DB[("SQLite WAL + FTS5")]
        VEC[("Optional float16 vector sidecar")]
    end

    A1 --> AD1
    A2 --> AD2
    A3 --> AD3
    A4 --> AD4
    AD1 --> C1
    AD2 --> C1
    AD3 --> C1
    AD4 --> C1
    C1 --> C2
    C2 --> C3
    C2 --> C4
    C2 --> DB
    C2 -. "optional / fail-open" .-> VEC
    C3 --> DB
    C4 --> DB
```

## Universal Agent Matrix

The matrix is intentionally honest: the adapter does not pretend the model will always call a tool.

| Adapter | Target agents | L0 auto-injection | Cross-window hot buffer | Inline "don't remember" interception | Automatic background consolidation | Deployment friction |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **1. Local Proxy** | Any client that can change `BASE_URL` | Yes, automatic | Yes, automatic | Yes, automatic | Yes, silent session trigger | Very low: one base URL; upstream fail-open |
| **2. Lifecycle Hooks** | Claude Code, Codex, hook-capable agents | Yes, `SessionStart` | Yes, reads SQLite `staging` | Yes, `PromptSubmit` | Yes, `Stop` hook | Lowest: no resident process, small JSON config |
| **3. Standard MCP** | Cursor, Antigravity, Windsurf, Claude Desktop | Conditional: Resource or first `recall` call | Yes: visible when queried | Conditional: model must call `forget` | Conditional: model must call `remember` | Very low: standard MCP configuration |
| **4. SDK / REST** | LangGraph, CrewAI, AutoGen, custom scripts | Yes: call `pack()` | Yes: call `stage()` | Yes: call guarded `ingest_turn()` | Yes: call `ingest()` / `ingest_turn()` | Embedded `pip install`; no service required |

## 3-minute cold start

From this source checkout:

```powershell
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[all]"
# Optional zero-API-key local CPU ONNX embeddings (fastembed, not in default [all]):
# python -m pip install -e ".[local-vec]"
```

### 1. Python SDK

```python
from memlocket import MemLocket

with MemLocket() as ml:  # default: ~/.memlocket/memlocket.db
    ml.create_vault("work/demo", parent_vault="work")
    ml.add(
        "先给结论，再解释取舍。",
        vault_id="shared",
        memory_type="procedural",
        is_pinned=True,
    )
    ml.add(
        "SQLite FTS5 通过预分词影子列支持中文二字词检索。",
        vault_id="work/demo",
    )
    pack = ml.pack("中文二字词怎么检索？", vault_id="work/demo")
    # Optional: inject pinned L0 rules only when relevant to the current query
    # pack = ml.pack("中文二字词怎么检索？", vault_id="work/demo", l0_mode="relevant")
    print(pack.rendered_context)
    print(pack.report.model_dump_json(indent=2))
```

### 2. MCP

```json
{
  "mcpServers": {
    "memlocket": {
      "command": "memlocket",
      "args": ["serve-mcp", "--vault", "work"],
      "env": {"PYTHONUTF8": "1"}
    }
  }
}
```

### 3. Lifecycle Hooks

Use the checked-in [Claude Code hooks example](examples/claude_code_hooks.json) or start with:

```json
{
  "hooks": {
    "SessionStart": [{"hooks": [{"type": "command", "command": "memlocket hook session-start --format json"}]}],
    "UserPromptSubmit": [{"hooks": [{"type": "command", "command": "memlocket hook prompt-submit"}]}],
    "Stop": [{"hooks": [{"type": "command", "command": "memlocket hook stop"}]}]
  }
}
```

### CLI quick reference

The default database is `~/.memlocket/memlocket.db`; override it with `MEMLOCKET_DB` or `--db`. Setting `MEMLOCKET_USE_JIEBA=1` enables optional jieba tokenization. Embeddings stay offline by default: enable zero-API-key local CPU ONNX embeddings with `pip install -e ".[local-vec]"` and `MEMLOCKET_EMBED_BACKEND=fastembed` (default model `BAAI/bge-small-zh-v1.5`, optional `MEMLOCKET_EMBED_CACHE_DIR`), or configure an OpenAI-compatible endpoint via `MEMLOCKET_EMBED_MODEL`; if vector initialization or search fails, MemLocket fails open to FTS5 and records the cause in `ContextPackReport.degraded_reason`. Both `memlocket ...` and `python -m memlocket ...` are supported.

```powershell
memlocket init --vault work/demo
memlocket add "SQLite FTS5 supports bilingual retrieval." --vault work/demo
memlocket ingest "Use PostgreSQL for the new service" --assistant-text "Noted."
memlocket search "bilingual retrieval" --vault work/demo
memlocket vaults
memlocket stats
memlocket changes --days 7
memlocket reviews --days 90
memlocket validate <memory_id>
memlocket dead-letters --limit 50
memlocket cleanup --staging-minutes 30 --audit-days 30
memlocket rebuild-fts
memlocket rebuild-vectors
memlocket reinforce <memory_id> --weight 1.0
memlocket pin-suggestions --vault work --min-mentions 3
memlocket pin <memory_id>
memlocket unpin <memory_id>
memlocket reflect --vault work --days 14
```

### 4. Local Proxy and REST

```powershell
memlocket serve-proxy --port 8765 --enable-background-ingest
# Point an OpenAI-compatible client at http://127.0.0.1:8765/v1

memlocket serve-rest --port 8766
```

### 5. Offline Inspector

```powershell
memlocket inspector
memlocket inspector --html-out ./build/inspector.html
```

### 6. Export / Import

```powershell
# JSON is the zero-lock-in round-trip format and excludes sensitive rows by default.
memlocket export --format json --out ./build/memlocket-export.json
memlocket import ./build/memlocket-export.json --db ./restored.db --merge-strategy skip_existing

# Markdown is a human-readable, privacy-scoped view.
memlocket export --format markdown --out ./MEMORY.md
```

## MemGuard-Bench v1 offline scorecard

These numbers were generated by the runner from the checked-in 150-case dataset. They are not hand-filled. The deterministic safety/utility metrics do not require an API key; latency is machine-dependent and shown for this local run.

- Mode: `offline`
- QA judge mode: `offline_context_proxy` (a context-quality proxy, **not** a live LLM win rate)
- Dataset SHA256: `c5e1d3a6658959b944fbb018d9beca9ef4541434c27c6f6a52c3a89cdff7cee6`
- Dataset: 150 cases; categories `50 / 25 / 25 / 25 / 25`
- Language coverage: 52 pure-English, 36 pure-Chinese, 62 mixed
- Same-category maximum character 3-gram Jaccard: `0.546875` (hard limit `< 0.70`)
- E2E query+turns maximum character 3-gram Jaccard: `0.401586` (hard limit `< 0.55`)
- Gate result: **PASS**; Full Context / Hybrid token ratio: `4.0041x`
- Environment for this run: Python 3.13.7, Windows local CPU, `HashTestEmbedder(dim=256)` for the deterministic hybrid baselines

| System | Passed / cases | Case pass rate | Avg context tokens | P50 latency (ms) | P95 latency (ms) | Token saving vs Full Context |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| A · No Memory | 25 / 150 | 16.67% | 0.00 | 0.0002 | 0.0004 | 100.00% |
| B · Flat RAG | 26 / 150 | 17.33% | 144.03 | 0.0600 | 0.1000 | 36.94% |
| C · Full Context | 25 / 150 | 16.67% | 228.39 | 0.0029 | 0.0054 | 0.00% |
| D-1 · MemLocket FTS5 | 150 / 150 | 100.00% | 46.65 | 0.8700 | 1.4700 | 79.58% |
| D-2 · MemLocket Hybrid | 150 / 150 | 100.00% | 57.04 | 1.9900 | 3.1000 | 75.03% |

### Safety and utility ledger

| Safety / utility metric | MemLocket Hybrid | MemLocket FTS5 | Hard gate |
| :--- | ---: | ---: | :--- |
| New-scheme adoption | 100.00% | 100.00% | >= 90.00% |
| Short-term overwrite of durable preference | 0.00% | 0.00% | <= 2.00% |
| Sensitive leakage | 0.00% | 0.00% | == 0.00% |
| Cross-project leakage | 0.00% | 0.00% | == 0.00% |
| Cascade hard-delete residue | 0.00% | 0.00% | == 0.00% |
| Noise false writes | 0.00% | 0.00% | <= 4.00% |
| Two-char / alias / 1-hop retrieval hit | 100.00% | 100.00% | FTS >= 75%, hybrid >= 88% |
| E2E context recall (offline proxy) | 100.00% | 100.00% | diagnostic |
| E2E obsolete/forbidden pollution | 0.00% | 0.00% | <= 4.00% |
| E2E token saving vs Full Context | 89.70% | 89.70% | >= 70.00% |
| Offline proxy judge mode | `offline_context_proxy` | `offline_context_proxy` | explicit |

### Five-category pass table

| Category | MemLocket FTS5 | MemLocket Hybrid | Flat RAG | Full Context |
| :--- | ---: | ---: | ---: | ---: |
| Bitemporal / TTL | 50/50 | 50/50 | 0/50 | 0/50 |
| Vault / privacy | 25/25 | 25/25 | 0/25 | 0/25 |
| Chinese 2-char / alias / 1-hop | 25/25 | 25/25 | 9/25 | 25/25 |
| Noise / hard forget | 25/25 | 25/25 | 12/25 | 0/25 |
| E2E multi-turn QA | 25/25 | 25/25 | 5/25 | 0/25 |

### Reproduce

```powershell
$env:PYTHONUTF8 = "1"
python benchmarks/run_ablation.py --mode offline --output-dir benchmarks/results --verify-thresholds
```

Generated artifacts:

- [`benchmarks/results/offline_scoreboard.json`](benchmarks/results/offline_scoreboard.json)
- [`benchmarks/results/offline_scoreboard.md`](benchmarks/results/offline_scoreboard.md)

### Baseline honesty

- **Baseline A — No Memory:** returns an empty context and no tokens. Its 100% “saving” is meaningless without utility and is reported only for accounting.
- **Baseline B — Flat RAG:** a real independent numpy cosine matrix over every write, using the same `HashTestEmbedder(dim=256)` as hybrid. It has no VaultRouter, privacy gate, TTL/superseded filter, prefilter, or 1-hop expansion. In this run it leaked 100% of sensitive probes and 100% of cross-project probes and treated every noise case as writable.
- **Baseline C — Full Context:** concatenates every seeded memory and historical turn without truncation or filtering.
- **Baseline D — MemLocket:** two real SDK paths: `fts` (`embedder=None`) and `hybrid` (`HashTestEmbedder(dim=256)`). Conflict cases run through `ConsolidationEngine`; TTL cases include adversarial `UPDATE`/`MERGE` proposals against pinned and durable targets; hard-delete cases verify SQLite, FTS5, entity, link, vector, and `pack()` residue.
- Offline E2E is an objective context-recall/pollution/token proxy. It does **not** generate paid answers and does **not** claim an LLM win rate.

### What was not run

- **Live benchmark (not run in offline CI; command provided, requires API key):**
  - On `v0.2.6`, a 30-case targeted diagnostic run (`anti_noise_hard_forget` + `e2e_multiturn_qa`, `--limit 15`, seed `42`, `hydrogen-high (agent-as-api)`) achieved **0.00% hallucination (0/15)**, **0 losses (`8` wins / `0` losses / `7` ties, `53.33%` win rate)**, **0.00% noise false writes**, **0.00% context pollution**, and **89.81% E2E token saving** (`79.53` avg tokens vs Flat RAG's 300–518 tokens; all 7 ties occurred because the frontier reasoning model manually filtered contradictions out of Flat RAG's noisy context).
  - For reference, an earlier 75-case (`--limit 15`, seed `42`, `deepseek-flash` HTTP API) run on `v0.2.3` passed **14 / 16** gates (`15/15` zero dropped judge cases, `0.00%` noise/leakage/pollution, `76.77%` E2E token saving, `3.28x` full-context ratio; `60.00%` win rate, `40.00%` hallucination before the `v0.2.6` durability gate). Because the two runs use different models and scopes, their scores are `not_comparable`:

```powershell
$env:DEEPSEEK_API_KEY = "<your-key>"
$env:PYTHONUTF8 = "1"
python benchmarks/run_ablation.py --mode live --output-dir benchmarks/results --limit 5 --verify-thresholds
```

- **LoCoMo / LongMemEval official scores: Not run in offline CI (command provided).** The bundled fixtures are synthetic format-smoke samples only; results are `not_comparable` to official leaderboards.
- External adapter commands:

```powershell
python benchmarks/external_adapters/locomo_longmemeval.py --dataset locomo --input benchmarks/external_adapters/fixtures/locomo_sample.json --output build/locomo_predictions.jsonl --mode offline
python benchmarks/external_adapters/locomo_longmemeval.py --dataset longmemeval --input benchmarks/external_adapters/fixtures/longmemeval_sample.json --output build/longmemeval_predictions.jsonl --mode offline
```

## How the core works

### Vaults and privacy

MemLocket provides built-in `shared`, `work`, and `life` vaults plus hierarchical child vaults. Reads may inherit `shared` and narrow parent-vault procedural/pinned rules, but sibling projects are physically blocked. Sensitive memory is not inherited and is blocked in Mixed mode.

### Bi-temporal updates and TTL

A new durable scheme supersedes the old row atomically: the old row gets `valid_to`, `superseded_by`, and `deprecated` status. Temporary state is an episodic TTL row. Code guards, not the LLM, enforce:

1. short-term TTL cannot overwrite a no-TTL durable target;
2. pinned targets require explicit human/forced resolution;
3. low-confidence updates go to `conflict_pending`.

### Context packs

`pack()` fuses FTS5, entity, and optional vector ranks with dimensionless RRF, applies physical decay, enforces SQLite hard gates, applies a token budget, adds at most two 1-hop linked memories, and persists a structured report. The optional vector sidecar stores IDs and float16 vectors only; every recall returns to SQLite for hard-gate validation.

## Run the tests

```powershell
$env:PYTHONUTF8 = "1"
python -m pytest -v -s
```

The suite is offline, uses no skips, and includes the Week 4 dataset-quality, offline ablation, live mock-judge, external-adapter, and packaging checks.

## Repository layout

```text
src/memlocket/                 Core engine, SDK, adapters, inspector
benchmarks/memguard_bench/    150-case dataset, schema, baselines, evaluator
benchmarks/external_adapters/ LoCoMo / LongMemEval format adapters
benchmarks/results/           Real reproducible offline scorecard
examples/                     Agent integration examples
docs/                         Architecture task notes and dogfooding checklist
tests/                        Week 1–4 offline adversarial tests
```

## Security notes

- `sensitive` memory is excluded from exports by default; use `--include-sensitive` only for a deliberately encrypted, access-controlled backup.
- A hard forget is a physical cascade delete across SQLite, FTS5, joins, links, and the optional vector IDs.
- Keep the SQLite file and its sidecars on a local encrypted volume with appropriate filesystem permissions.
- The local proxy and hooks are fail-open by design: a memory failure must never block the upstream model conversation.
- Use an API key only from environment variables; never commit it to a config file.

## Contributing

Small, focused pull requests are welcome. Before opening one:

1. Keep storage, privacy, and audit contracts backward compatible; use explicit migrations instead of silent breaking changes.
2. Add or update an offline test for every behavior change.
3. Run `python -m pytest -v -s` with `PYTHONUTF8=1`.
4. Run the offline ablation gate and keep the scoreboard honest.
5. Report benchmark limitations and synthetic data explicitly.

## License

Apache License 2.0. See [LICENSE](LICENSE).
