# tb-eval-harness 项目架构与编码规范（PROJECT_SPEC）

## 1. 项目概述与范围边界

**项目名称**：`tb-eval-harness`（Terminal-Bench 独立评测框架与全链路轨迹诊断管线）

**核心定位**：不依赖 LangSmith、DeepEval、Inspect AI 等第三方评测框架，从零构建一套面向 **Terminal-Bench** 容器化任务的独立评测执行引擎（Eval Harness）与自动化轨迹分析管线（4-Stage Trace Pipeline）。项目旨在解决传统基准评测“只出 0/1 总分、难以诊断根因、回归测试昂贵、脚手架与基准强耦合”的工程痛点。

**核心目标（Phase 1，当前实现范围）**：

1. **独立且解耦的容器评测引擎**：支持任意符合 Terminal-Bench（Harbor 格式）的任务加载、Docker 沙盒严格防作弊隔离、Oracle 标准答案自检，以及白盒/外部多类型 Agent 的统一接入。
2. **全链路结构化 Tracing**：无侵入记录每步交互的思考过程、工具入参、容器标准输出、退出码、耗时与 Token 消耗。
3. **四阶段自动化轨迹分析与数据管线**：基于统一 Trace 完成确定性过程解析、两级错误归因与聚类（规则初筛 + 经人工标注校准的 LLM-as-a-Judge）、多维消融报告生成，以及 **`Single-Step` 轻量回归用例集自动抽取**。
4. **评测驱动的脚手架迭代闭环**：通过自研极简白盒 Bash Agent（`v1 → v2 → v3`）与开源基线（如 `mini-swe-agent`）的对比实验，完整跑通“评测 → 归因 → 回归验证 → 改造 → 复测”闭环。

**明确的非目标（Out of Scope / 后续阶段预留）**：

- **不实现 Runtime Guardrail / HITL**：严格区分离线评测（Evaluation）与运行时护栏（Guardrail），本仓库当前不混入在线拦截逻辑。
- **确定性测试脚本增强与部分分判分（Phase 2 预留）**：当前阶段直接复用 Terminal-Bench 原生容器测试脚本作为 Outcome 基准，仅在 `Scorer` / `Verifier` 接口层预留扩展点，待 Phase 1 跑通后再迭代测试审计与增强机制。

---

## 2. 系统架构与核心数据流

```plaintext
[主线一：独立评测执行引擎 (Independent Eval Harness)]
Terminal-Bench 任务目录 ──► TaskLoader ──► DockerSandboxRunner (构建/启动/严格隔离 tests/)
                                                    │
被测 Agent 适配层                                    │ (1) Oracle 模式: 注入 solve.sh 验证基建
 ├─ BaseStepAgent (自研白盒 v1/v2/v3) ◄─ 步级交互 ─► │ (2) Agent 模式: 交互循环 + 步数/超时熔断
 └─ BaseExternalAgent (外部开源 Agent)               │ (3) 停机后注入 tests/ 执行 pytest 判分
                                                    ▼
                                      [Stage 1] 统一 TrialTrace (JSONL)
                                                    │
[主线二：自动化轨迹分析与数据管线 (4-Stage Trace Pipeline)]
                                                    ▼
                    [Stage 2] DeterministicParser (步数/报错率/命令阶段/死循环/首错启发式)
                                                    │
                                                    ▼
人工标注校准集 ──(计算 Agreement)──► [Stage 3] TwoLevelAttributor (规则硬故障 + LLM 语义归因)
                                                    │
                                   ┌────────────────┴────────────────┐
                                   ▼                                 ▼
                   [Stage 4-A] ReportGenerator       [Stage 4-B] SingleStepExporter & Runner
                   (Resolved/pass^k/故障桶/成本)      (截取 History[0:k] 脱离容器秒级回归)
```

---

## 3. 仓库目录结构规范

```
tb-eval-harness/
├── PROJECT_SPEC.md                 # 本架构与编码规范文档
├── pyproject.toml                  # 依赖与 CLI 入口配置（uv 管理）
├── configs/
│   ├── models.yaml                 # OpenAI 兼容模型配置（DeepSeek/Qwen/OpenAI）
│   └── eval_default.yaml           # 默认评测预算（max_steps, timeout, concurrency）
├── data/
│   ├── tasks/                      # 存放抽样后的 Terminal-Bench 任务目录
│   ├── calibration/                # 人工标注校准集（用于验证 LLM Judge 一致率）
│   └── single_step_sets/           # Stage 4-B 自动导出的单步回归测试集（JSONL）
├── runs/                           # 实验产物（按 run_id 隔离，加入 .gitignore）
├── src/tb_eval/
│   ├── __init__.py
│   ├── cli.py                      # 统一命令行入口（oracle / run / analyze / single-step）
│   ├── schemas.py                  # 所有核心 Pydantic 数据契约
│   ├── task_loader.py              # Terminal-Bench (Harbor / Legacy v1) 任务解析器
│   ├── sandbox/
│   │   ├── docker_runner.py        # 容器生命周期、隔离执行、tar 注入 tests/ 与判分
│   │   └── verifier.py             # 确定性测试执行器（预留 Phase 2 增强接口）
│   ├── agents/                     # [Milestone 2+]
│   ├── harness/                    # [Milestone 2+]
│   └── pipeline/                   # [Milestone 3+]
└── tests/                          # 评测框架自身的单元测试（pytest）
```

---

## 4. 关键工程约束与防作弊协议

1. **沙盒测试强隔离（防 Reward Hacking）**：
   - 容器启动并移交 Agent 执行期间，容器文件系统中**绝对禁止包含** `tests/` 和 `solution/` 目录。
   - 仅当 Agent 返回 `finish` 或触达步数/时间熔断停机后，才由宿主机侧通过 Docker SDK `put_archive`（tar 流）将 `tests/` 注入容器指定目录并执行校验脚本。
2. **命令防挂死与输出截断**：
   - 每次 `container.exec_run` 必须在容器内通过 `timeout <step_timeout> bash -c ...` 包裹，防止交互式命令（如 `vim`、阻塞进程）永久锁死线程。
   - 超过长度阈值（默认 4000 字符）的命令输出需采用**头尾保留 + 中间省略标记**截断后再喂回给 Agent。
3. **断点续跑与容器强制清理**：
   - 每次运行生成唯一 `run_id`，`traces.jsonl` 采用逐条追加写入（Flush）；重新启动同一 `run_id` 时自动跳过已完成的 `(task_id, trial_idx)` 组合。
   - 所有容器操作必须放在 `try ... finally` 中执行 `container.remove(force=True)`，杜绝残留僵尸容器。
4. **实验指纹可复现性**：
   - 每次 `run` 自动写入 `config_snapshot.json`，记录模型名、温度参数、System Prompt 的 SHA-256 哈希、最大步数、当前 Git Commit 及运行时间戳。
5. **模型调用与依赖规范**：
   - Python 3.11+、Pydantic v2、Docker Python SDK (`docker`)、OpenAI Python SDK (`openai`)、Typer、Rich、Pytest。
   - 统一使用 OpenAI 兼容协议读取环境变量（`OPENAI_API_KEY`、`OPENAI_BASE_URL`）。

---

## 5. 分阶段开发路线图（Milestones）

| 阶段 | 核心交付模块 | 验收标准（Definition of Done） |
| --- | --- | --- |
| Milestone 1：底座与 Oracle 自检 | 项目脚手架、`schemas.py`、`task_loader.py`、`docker_runner.py`、`verifier.py`、`cli.py (oracle)` | 针对本地 Terminal-Bench 任务，一条命令 `tb-eval oracle --tasks-dir ...` 完成镜像构建、容器隔离运行 `solve.sh`、注入 `tests/` 判分、清理容器，且输出 100% 通过。 |
| Milestone 2：白盒 Agent 与全链路 Trace 采集 | `llm_client.py`、`base.py`、`whitebox_bash.py (v1)`、`engine.py`、`trace_store.py`、`cli.py (run)` | 用真实模型跑通 3–5 道题，支持最大步数熔断与中断后续跑，产出完整 `config_snapshot.json` 与标准 `traces.jsonl`。 |
| Milestone 3：轨迹解析、两级归因与人工校准 | `parser.py`、`attributor.py`、`calibration.py`、`reporter.py`、`cli.py (analyze)` | 零 Token 完成确定性过程解析；跑通两级错误归因；实现人工标注与 LLM Judge 的 Agreement / Cohen's κ 计算；生成 Markdown 诊断报告。 |
| Milestone 4：Single-Step 闭环、消融与外部适配 | `single_step.py`、`whitebox_bash.py (v2/v3)`、1 个外部 Agent 适配器（如 `mini-swe-agent`） | 自动从失败 Trace 导出 `Single-Step` 回归集并实现无 Docker 秒级评测；跑通 `v1 → v2 → v3` 消融与外部 Agent 接入。 |
