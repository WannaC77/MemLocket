# MemLocket

**[English](README.md) | 中文**

> **面向所有 AI Agent 的本地优先、Vault 硬隔离、可审计记忆引擎。**
> 单文件 SQLite 正本 · 零 C 扩展中文 FTS5 · 隐私铁闸 · 玻璃盒上下文报告 · 对全 Agent 生态诚实声明能力边界的适配层。

MemLocket 是一个轻量嵌入式记忆引擎，面向 Coding Agent、桌面 LLM 客户端、MCP 工具与 Python 工作流。它把长期事实与偏好保存在单一 SQLite 数据库中，用受保护的 TTL 路径处理临时状态，并为每次召回返回可解释的 `ContextPackReport`：哪些记忆入选、哪些被排除、为什么。

## 为什么选择 MemLocket

- **单文件 SQLite WAL 正本** —— 记忆、实体、关联、FTS5 与审计日志统一归一化；无服务端、无 Docker 依赖。
- **零 C 扩展中文 FTS5** —— 默认使用确定性 CJK Bigram 与英文/代码标识符分词；`jieba` 只是可选插件，不是硬依赖。
- **Vault 隐私铁闸** —— 层级命名空间 `shared` / `work` / `life` / `work/<project>`；`sensitive` 仅在“精确且非 Mixed 的主 Vault”中可读。
- **玻璃盒 `ContextPackReport`** —— 逐条解释 RRF 排名、物理衰减、Token 预算、Vault/隐私拦截、双时态替换、TTL 过期、1 跳扩展，以及向量降级或待重建时的 `degraded_reason` 透明审计字段。
- **Fail-Open 通用适配层** —— Local Proxy、Lifecycle Hooks、MCP、Python SDK 与 REST 在记忆引擎异常时保持上游 Agent 可用。
- **两阶段受控写入** —— 本地快筛、有界冲突召回、严格 Pydantic 计划校验，以及针对耐久度分类（`decision` / `ephemeral` / `background`，代码层确定性拦截 `IGNORED_BACKGROUND_NOTE`）、置顶规则、TTL、置信度与隐私混并的代码级闸门。

## 总体架构

```mermaid
flowchart TB
    subgraph Agents["Agent 接入面"]
        A1["桌面端 / OpenAI & Anthropic 客户端"]
        A2["支持生命周期钩子的 Coding Agent"]
        A3["MCP 原生 IDE 与桌面端"]
        A4["Python / LangGraph / 脚本"]
    end

    subgraph Adapters["四类诚实适配层"]
        AD1["本地 OpenAI / Anthropic Proxy"]
        AD2["Lifecycle Hooks CLI"]
        AD3["标准 MCP Server"]
        AD4["Python SDK & REST API"]
    end

    subgraph Core["MemLocket Core"]
        C1["Vault Router 与隐私铁闸"]
        C2["L0 + L1 混合 RRF 检索器"]
        C3["两阶段写入与双时态冲突引擎"]
        C4["治理 / 审计 / 导出 / 硬删"]
    end

    subgraph Store["本地正本"]
        DB[("SQLite WAL + FTS5")]
        VEC[("可选 float16 向量伴生层")]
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
    C2 -. "可选 / 自动降级" .-> VEC
    C3 --> DB
    C4 --> DB
```

## Universal Agent Matrix（通用 Agent 矩阵）

这张表刻意保持诚实：适配层不会假装模型一定会主动调用工具。

| 适配层 | 目标 Agent | L0 自动注入 | 跨窗口热缓冲 | 50ms “别记”拦截 | 自动后台归并 | 部署摩擦 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **1. Local Proxy** | 所有能修改 `BASE_URL` 的客户端 | 是，全自动 | 是，全自动 | 是，全自动 | 是，会话静默触发 | 极低：改一行 URL；上游自动 Fail-Open |
| **2. Lifecycle Hooks** | Claude Code、Codex、支持 Hook 的 Agent | 是，`SessionStart` | 是，读取 SQLite `staging` | 是，`PromptSubmit` | 是，`Stop` 钩子 | 最低：无常驻进程，几行 JSON 配置 |
| **3. Standard MCP** | Cursor、Antigravity、Windsurf、Claude Desktop | 条件式：Resource 或首轮 `recall` | 是：查询即可见 | 条件式：模型需主动调 `forget` | 条件式：模型需主动调 `remember` | 极低：标准 MCP 配置 |
| **4. SDK / REST** | LangGraph、CrewAI、AutoGen、自研脚本 | 是：调用 `pack()` | 是：调用 `stage()` | 是：调用受控 `ingest_turn()` | 是：调用 `ingest()` / `ingest_turn()` | 嵌入式 `pip install`，无需常驻服务 |

## 3 分钟冷启动

从当前源码目录开始：

```powershell
python -m venv .venv
# Windows PowerShell：
.\.venv\Scripts\Activate.ps1
# macOS/Linux：
# source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[all]"
# 可选零 API Key 本地 CPU ONNX 语义嵌入（fastembed，独立可选组，不进默认 [all]）：
# python -m pip install -e ".[local-vec]"
```

### 1. Python SDK

```python
from memlocket import MemLocket

with MemLocket() as ml:  # 默认：~/.memlocket/memlocket.db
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
    # 可选：按当前查询相关性动态筛选 L0 置顶规则（未命中规则写入 L0_NOT_RELEVANT 审计）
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

可直接使用仓库内的 [Claude Code hooks 示例](examples/claude_code_hooks.json)，或从下面开始：

```json
{
  "hooks": {
    "SessionStart": [{"hooks": [{"type": "command", "command": "memlocket hook session-start --format json"}]}],
    "UserPromptSubmit": [{"hooks": [{"type": "command", "command": "memlocket hook prompt-submit"}]}],
    "Stop": [{"hooks": [{"type": "command", "command": "memlocket hook stop"}]}]
  }
}
```

### 常用 CLI

默认数据库为 `~/.memlocket/memlocket.db`，可用 `MEMLOCKET_DB` 或 `--db` 覆盖。设置 `MEMLOCKET_USE_JIEBA=1` 可启用可选 jieba 分词；向量嵌入默认完全离线——可通过 `pip install -e ".[local-vec]"` 搭配 `MEMLOCKET_EMBED_BACKEND=fastembed` 启用零 API Key 本地 CPU ONNX 语义向量（默认模型 `BAAI/bge-small-zh-v1.5`，可选 `MEMLOCKET_EMBED_CACHE_DIR`），或配置 `MEMLOCKET_EMBED_MODEL` 接入 OpenAI 兼容接口；若向量初始化、模型切换或检索异常，引擎自动 Fail-Open 降级为 FTS5 并在 `ContextPackReport.degraded_reason` 记录原因。`memlocket ...` 与 `python -m memlocket ...` 均可使用。

```powershell
memlocket init --vault work/demo
memlocket add "SQLite FTS5 支持中英文检索。" --vault work/demo
memlocket ingest "新服务改用 PostgreSQL" --assistant-text "已记录。"
memlocket search "中英文检索" --vault work/demo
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

### 4. Local Proxy 与 REST

```powershell
memlocket serve-proxy --port 8765 --enable-background-ingest
# 将 OpenAI 兼容客户端的 Base URL 指向 http://127.0.0.1:8765/v1

memlocket serve-rest --port 8766
```

### 5. 离线 Inspector

```powershell
memlocket inspector
memlocket inspector --html-out ./build/inspector.html
```

### 6. 导出 / 导入

```powershell
# JSON 是零锁定的往返格式；默认排除 sensitive 行。
memlocket export --format json --out ./build/memlocket-export.json
memlocket import ./build/memlocket-export.json --db ./restored.db --merge-strategy skip_existing

# Markdown 是隐私受控、供人阅读的视图。
memlocket export --format markdown --out ./MEMORY.md
```

## MemGuard-Bench v1 离线成绩单

以下数字由仓库中的 150 条数据集经运行器真实产出，不是手填。确定性安全/效用指标不需要 API Key；延迟与机器性能有关，这里展示本机一次运行结果。

- 模式：`offline`
- QA 评委口径：`offline_context_proxy`（客观上下文代理，**不是**真实 LLM 胜率）
- 数据集 SHA256：`c5e1d3a6658959b944fbb018d9beca9ef4541434c27c6f6a52c3a89cdff7cee6`
- 数据集：150 条；五科精确为 `50 / 25 / 25 / 25 / 25`
- 语言覆盖：纯英文 52 条、纯中文 36 条、中英混排 62 条
- 同科最大字符 3-gram Jaccard：`0.546875`（硬门槛 `< 0.70`）
- 端到端 query+turns 最大字符 3-gram Jaccard：`0.401586`（硬门槛 `< 0.55`）
- 门禁结果：**PASS**；全量上下文 / Hybrid 平均 Token 比：`4.0041x`
- 本次运行环境：Python 3.13.7、Windows 本机 CPU、确定性混合基线使用 `HashTestEmbedder(dim=256)`

| 系统 | 通过 / 用例 | 用例通过率 | 平均上下文 Token | P50 延迟（毫秒） | P95 延迟（毫秒） | 相对全量上下文节省 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| A · 无记忆 | 25 / 150 | 16.67% | 0.00 | 0.0002 | 0.0004 | 100.00% |
| B · 扁平 RAG | 26 / 150 | 17.33% | 144.03 | 0.0600 | 0.1000 | 36.94% |
| C · 全量上下文 | 25 / 150 | 16.67% | 228.39 | 0.0029 | 0.0054 | 0.00% |
| D-1 · MemLocket FTS5 | 150 / 150 | 100.00% | 46.65 | 0.8700 | 1.4700 | 79.58% |
| D-2 · MemLocket Hybrid | 150 / 150 | 100.00% | 57.04 | 1.9900 | 3.1000 | 75.03% |

### 安全与效用账本

| 安全 / 效用指标 | MemLocket Hybrid | MemLocket FTS5 | 硬门槛 |
| :--- | ---: | ---: | :--- |
| 新方案采纳率 | 100.00% | 100.00% | >= 90.00% |
| 短期状态误覆盖长期偏好 | 0.00% | 0.00% | <= 2.00% |
| 敏感信息泄露率 | 0.00% | 0.00% | == 0.00% |
| 跨项目串台率 | 0.00% | 0.00% | == 0.00% |
| 级联硬删残留率 | 0.00% | 0.00% | == 0.00% |
| 噪音误写率 | 0.00% | 0.00% | <= 4.00% |
| 中文 2 字 / 别名 / 1 跳命中率 | 100.00% | 100.00% | FTS >= 75%，混合 >= 88% |
| 端到端上下文召回（离线代理） | 100.00% | 100.00% | 诊断项 |
| 端到端旧事实 / 禁忌污染率 | 0.00% | 0.00% | <= 4.00% |
| 端到端相对全量上下文 Token 节省 | 89.70% | 89.70% | >= 70.00% |
| 离线代理评委口径 | `offline_context_proxy` | `offline_context_proxy` | 显式标注 |

### 五分科通过表

| 分科 | MemLocket FTS5 | MemLocket Hybrid | 扁平 RAG | 全量上下文 |
| :--- | ---: | ---: | ---: | ---: |
| 双时态 / TTL | 50/50 | 50/50 | 0/50 | 0/50 |
| Vault / 隐私 | 25/25 | 25/25 | 0/25 | 0/25 |
| 中文 2 字 / 别名 / 1 跳 | 25/25 | 25/25 | 9/25 | 25/25 |
| 防噪 / 硬删 | 25/25 | 25/25 | 12/25 | 0/25 |
| 多轮端到端问答 | 25/25 | 25/25 | 5/25 | 0/25 |

### 复现

```powershell
$env:PYTHONUTF8 = "1"
python benchmarks/run_ablation.py --mode offline --output-dir benchmarks/results --verify-thresholds
```

生成物：

- [`benchmarks/results/offline_scoreboard.json`](benchmarks/results/offline_scoreboard.json)
- [`benchmarks/results/offline_scoreboard.md`](benchmarks/results/offline_scoreboard.md)

### 基线诚实性

- **Baseline A — 无记忆：** 返回空上下文、0 Token。它的 100% “节省”没有效用意义，仅用于账本完整性。
- **Baseline B — 扁平 RAG：** 真正独立的 numpy 余弦矩阵，所有写入直接压平，使用与 Hybrid 相同的 `HashTestEmbedder(dim=256)`。它没有 VaultRouter、隐私铁闸、TTL/superseded 过滤、prefilter 或 1 跳扩展。本次运行中，敏感探针与跨项目探针均泄露，并且所有噪音用例都被当作可写内容。
- **Baseline C — 全量上下文：** 按时间序拼接所有种子记忆和历史轮次，不做裁剪或过滤。
- **Baseline D — MemLocket：** 两条真实 SDK 路径：`fts`（`embedder=None`）与 `hybrid`（`HashTestEmbedder(dim=256)`）。冲突用例走 `ConsolidationEngine`；TTL 用例包含针对置顶/长期目标的对抗性 `UPDATE`/`MERGE` 提案；硬删用例验证 SQLite、FTS5、实体、链接、向量与 `pack()` 均无残留。
- 离线端到端是客观的上下文召回/污染/Token 代理指标。它**不会**生成付费答案，也**不会**宣称 LLM 胜率。

### 本次未运行的内容

- **Live 实盘基准（离线 CI 不运行，已提供复现命令，需用户自备 API Key）：**
  - 在 `v0.2.6` 的 30 题定向实盘诊断（`anti_noise_hard_forget` + `e2e_multiturn_qa`，`--limit 15`，seed `42`，`hydrogen-high (agent-as-api)`）中，实现 **0.00% 幻觉（0/15）**、**0 败局（`8` 胜 / `0` 负 / `7` 平，`53.33%` 胜率）**、**0.00% 噪音误写**、**0.00% 上下文污染** 与 **89.81% 端到端 Token 节省**（平均 `79.53` tokens，对比扁平 RAG 300–518 tokens；7 场平局均因强推理模型硬读通了扁平 RAG 的冗余脏上下文）。
  - 作为历史对照，`v0.2.3` 的 75 题实盘盲审（`--limit 15`，seed `42`，`deepseek-flash` HTTP API）通过 **14 / 16** 项门禁（`15/15` 零掉题、`0.00%` 噪音误写/隐私泄露/污染、`76.77%` E2E Token 节省、`3.28x` 全量压缩比；在 `v0.2.6` 耐久度闸门前为 `60.00%` 胜率、`40.00%` 幻觉）。两次测试模型与题量口径不同，彼此 `not_comparable`：

```powershell
$env:DEEPSEEK_API_KEY = "<your-key>"
$env:PYTHONUTF8 = "1"
python benchmarks/run_ablation.py --mode live --output-dir benchmarks/results --limit 5 --verify-thresholds
```

- **LoCoMo / LongMemEval 官方榜单分数：Not run in offline CI (command provided)。** 仓库内 fixture 仅为合成格式烟测样本，结果属于 `not_comparable`，不可与官方排行榜比较。
- 外部适配器命令：

```powershell
python benchmarks/external_adapters/locomo_longmemeval.py --dataset locomo --input benchmarks/external_adapters/fixtures/locomo_sample.json --output build/locomo_predictions.jsonl --mode offline
python benchmarks/external_adapters/locomo_longmemeval.py --dataset longmemeval --input benchmarks/external_adapters/fixtures/longmemeval_sample.json --output build/longmemeval_predictions.jsonl --mode offline
```

## 核心机制

### Vault 与隐私

MemLocket 内置 `shared`、`work`、`life` 与层级子 Vault。读取时可继承 `shared`，以及父 Vault 中窄范围的 procedural / pinned 规则；兄弟项目在物理上被阻断。Sensitive 记忆不参与继承，并在 Mixed 模式中无条件阻断。

### 双时态更新与 TTL

新的长期方案会原子替换旧行：旧行写入 `valid_to`、`superseded_by` 并变为 `deprecated`。临时状态写入带 TTL 的 episodic 行。以下闸门由代码而不是 LLM 执行：

1. 短期 TTL 不得覆盖无 TTL 的长期目标；
2. 置顶目标必须走显式人工/强制裁决；
3. 低置信度更新进入 `conflict_pending`。

### Context Pack

`pack()` 用无量纲 RRF 融合 FTS5、实体与可选向量排名，乘以物理衰减，执行 SQLite 硬门禁、Token 预算、最多两条 1 跳关联扩展，并持久化结构化报告。可选向量伴生层只保存 ID 与 float16 向量；每次召回都必须回 SQLite 走硬门禁。

## 运行测试

```powershell
$env:PYTHONUTF8 = "1"
python -m pytest -v -s
```

测试全离线、0 Skip，覆盖第 4 周的数据集质量、离线消融、Live Mock 盲评、外部适配器与开源打包检查。

## 仓库结构

```text
src/memlocket/                 核心引擎、SDK、适配层、Inspector
benchmarks/memguard_bench/     150 条数据集、Schema、基线、评分器
benchmarks/external_adapters/  LoCoMo / LongMemEval 格式适配器
benchmarks/results/            真实可复现的离线成绩单
examples/                      Agent 接入示例
docs/                          架构任务说明与狗粮清单
tests/                         第 1–4 周离线对抗测试
```

## 安全说明

- 默认导出会排除 `sensitive` 记忆；只有明确需要加密、受访问控制的备份时才使用 `--include-sensitive`。
- 硬删会跨 SQLite、FTS5、关联表、链接表与可选向量 ID 做物理级联删除。
- 请把 SQLite 文件与伴生文件放在本地加密卷上，并配置合适的文件系统权限。
- Local Proxy 与 Hooks 采用 Fail-Open：记忆引擎失败绝不能阻断上游模型对话。
- API Key 只从环境变量读取，禁止写入版本库或配置文件。

## 参与贡献

欢迎小而聚焦的 Pull Request。提交前请：

1. 保持存储、隐私与审计契约向后兼容；通过显式迁移演进，避免静默破坏性变更。
2. 为每个行为变化新增或更新离线测试。
3. 在 `PYTHONUTF8=1` 下运行 `python -m pytest -v -s`。
4. 运行离线消融门禁，并保持成绩单诚实。
5. 明确标注基准局限与合成数据。

## 许可证

Apache License 2.0。全文见 [LICENSE](LICENSE)。
