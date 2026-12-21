# TB-Eval-Harness

Independent, framework-free evaluation harness and 4-stage trace diagnostic pipeline for [Terminal-Bench](https://www.tbench.ai/) (supporting both Harbor `task.toml` and legacy `task.yaml` layouts). Built directly on Docker SDK, OpenAI-compatible clients, Pydantic v2, and Typer—without LangSmith, DeepEval, or Inspect AI.

## Architecture

```text
Task Dir (Harbor / Legacy)
  │
  ▼
[TaskLoader] ──► [DockerSandboxRunner] ◄───────────────────────┐
                        │ (isolated container; tests/ hidden)  │
                        ▼                                      │
                  [EvalEngine]  (--trials k, --concurrency, --resume)
                   ├── Whitebox Agent   (BaseStepAgent: whitebox_bash@v1)
                   └── External Agent   (BaseExternalAgent: mini-swe-agent)
                        │
                        ▼  (inject tests/ only after finish / budget cap)
               [DeterministicContainerVerifier] ──► reward.txt / exit_code
                        │
                        ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ Stage 1  Trace Store       traces.jsonl + config_snapshot.json      │
  │   ▼                                                                 │
  │ Stage 2  Rule Parser       parsed_metrics.jsonl (phase/loop/verify) │
  │   ▼                                                                 │
  │ Stage 3  2-Level Judge     attributions.jsonl (Rules + LLM Rubric)  │
  │   │         └─► Human Calibration (blind export, Agreement, κ)      │
  │   ▼                                                                 │
  │ Stage 4-A Multi-Dim Report report.md + summary.json (pass^k/pass@k) │
  │           + Cross-Run Diff (compare: FAIL->PASS / PASS->FAIL)       │
  │ Stage 4-B Single-Step Eval export failure slices -> 0-Docker replay │
  └─────────────────────────────────────────────────────────────────────┘
```

## Installation

**Requirements**: Python 3.11+, [`uv`](https://docs.astral.sh/uv/), and a running Docker daemon.

```bash
git clone https://github.com/Jinniandongtian/TB-Eval-Harness.git
cd TB-Eval-Harness
uv sync

# Configure API credentials via environment variables (see configs/models.yaml)
export DEEPSEEK_API_KEY="your-key"
# Optional: OPENAI_API_KEY / DASHSCOPE_API_KEY / *_BASE_URL

# Verify local installation (80 unit tests, no Docker or API needed)
uv run pytest -v
```

> To run official Terminal-Bench 2.0 benchmarks, clone the task repository into `data/tb2_official/` (gitignored) and use the curated Oracle-verified task lists in `configs/benchmark_*.txt`. Two lightweight sample tasks are included under `data/tasks/`.

## CLI Quickstart

### 1. Oracle Sanity Check (Infra & Task Vetting)
```bash
uv run tb-eval oracle --tasks-dir data/tasks --config configs/eval_default.yaml -j 2
```

### 2. Run Evaluation (Whitebox or External Agent)
```bash
# Whitebox agent with multi-trial pass^k sampling and checkpoint resume
uv run tb-eval run \
  --tasks-dir data/tb2_official \
  --tasks-file configs/benchmark_core.txt \
  --model deepseek-flash \
  --agent whitebox_bash --scaffold v1 \
  --trials 3 --max-steps 25 --concurrency 4 \
  --run-id tb2_v1_baseline --resume

# External agent adapter (mini-swe-agent) under identical container & verifier
uv run tb-eval run \
  --tasks-dir data/tasks \
  --model deepseek-flash \
  --agent mini-swe-agent --miniswe-backend protocol \
  --trials 1 --max-steps 15 --run-id miniswe_smoke
```

### 3. Analyze Traces (Stage 2–4A)
```bash
# Zero-cost offline deterministic parsing + Level 1 rules
uv run tb-eval analyze --run-id tb2_v1_baseline --skip-llm

# Full two-level attribution with LLM-as-a-Judge (all_at_once | binary_search)
uv run tb-eval analyze \
  --run-id tb2_v1_baseline \
  --judge-model deepseek-flash \
  --attribution-mode all_at_once \
  --llm-on-all-failures
```

### 4. Human Calibration Loop
```bash
# Export blind annotation set (hides judge predictions to prevent anchoring bias)
uv run tb-eval calibrate export \
  --run-id tb2_v1_baseline --blind \
  --output data/calibration/tb2_v1_baseline_blind.jsonl

# Score human annotations against LLM judge (Agreement, Cohen's kappa, Step ±1 Acc)
uv run tb-eval calibrate score \
  --input data/calibration/tb2_v1_baseline_annotated.jsonl \
  --attributions runs/tb2_v1_baseline/attributions.jsonl
```

### 5. Single-Step Container-Free Regression (Stage 4-B)
```bash
# Extract historical failure decision points into a fast regression set
uv run tb-eval single-step export \
  --run-id tb2_v1_baseline --run-id tb2_v1_screen --run-id tb2_v1_hard9 \
  --output data/single_step_sets/tb2_v1_regression.jsonl

# Replay candidate scaffold/model with zero Docker overhead
uv run tb-eval single-step run \
  --dataset data/single_step_sets/tb2_v1_regression.jsonl \
  --model deepseek-flash --scaffold v1 --concurrency 4 \
  --output runs/single_step_v1.json
```

### 6. Side-by-Side Run Comparison
```bash
uv run tb-eval compare \
  --run-id m2_smoke_deepseek --run-id m4_miniswe_smoke \
  --output runs/compare_whitebox_vs_miniswe.md
```

## Experimental Results

### End-to-End Benchmarks (`deepseek-flash`, `max_steps=25`, `0` Infra Errors)

| Run | Task Set | Agent | Resolved (Eff.) | $pass^1 \to pass^2 \to pass^3$ | Avg Steps | Verify Rate | Loop Rate | Cost (Total / Resolved) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `tb2_v1_screen` | 19 TB2 tasks × 1 | `whitebox_bash@v1` | **94.7%** (18/19) | 94.7% | 15.2 | 36.8% | 5.3% | \$1.53 / \$0.08 |
| `tb2_v1_hard9` | 9 TB2 hard × 1 | `whitebox_bash@v1` | **55.6%** (5/9) | 55.6% | 20.2 | 22.2% | 11.1% | \$1.78 / \$0.36 |
| `tb2_v1_baseline` | 10 core tasks × 3 | `whitebox_bash@v1` | **53.3%** (16/30) | **53.3% → 46.7% → 40.0%** ($pass@3$ 60.0%) | 22.5 | 23.3% | 30.0% | \$5.48 / \$0.34 |
| `m2_smoke_deepseek` | 2 sample tasks × 1 | `whitebox_bash@v1` | **100%** (2/2) | 100% | 4.0 | 100% | 0.0% | \$0.0035 / \$0.0017 |
| `m4_miniswe_smoke` | 2 sample tasks × 1 | `mini-swe-agent` | **100%** (2/2) | 100% | 3.0 | 100% | 0.0% | \$0.0017 / \$0.0009 |

- **Process Quality Signal** (`tb2_v1_baseline`): Overall avg process score `0.61` (`0.67` on passed trials vs `0.54` on failed trials); `66.7%` (20/30) of trials hit `max_steps`.

### LLM-as-a-Judge Calibration (`tb2_v1_baseline`, 14 Failure Traces)

| Strategy | Exact Agreement | Cohen's $\kappa$ | Step ±1 Acc | Avg Judge Cost | Avg Tokens | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`all_at_once`** *(default)* | **92.9%** (13/14) | **0.843** | **66.7%** | **\$0.0075 / trace** | 12.5k | **20.2s** |
| `binary_search` | 92.9% (13/14) | 0.853 | 50.0% | \$0.0375 / trace (5.0×) | 48.7k | 146.3s (7.2×) |

### Single-Step Fast Regression (`tb2_v1_regression.jsonl`, 38 Failure Slices)

- Replays 38 extracted failure contexts (`valid_tool_call`: 24, `avoid_loop_repeat`: 11, `must_verify_before_finish`: 2, `must_make_progress_or_edit`: 1) in **28.6s** for **\$0.27** (~50× faster and ~95% cheaper than a full Docker baseline).

## Repository Layout

```text
├── configs/                 # Model pricing/endpoints, sandbox defaults, benchmark task lists
├── data/tasks/              # Self-contained Harbor sample tasks for quick smoke tests
├── src/tb_eval/
│   ├── schemas.py           # Pydantic v2 contracts across Stages 1–4
│   ├── task_loader.py       # Harbor (task.toml) & legacy (task.yaml) parser
│   ├── sandbox/             # DockerSandboxRunner & DeterministicContainerVerifier
│   ├── agents/              # LLM client, WhiteboxBashAgent, adapters/mini_swe_agent.py
│   ├── harness/             # Thread-safe TraceStore & concurrent EvalEngine
│   ├── pipeline/            # parser, attributor, calibration, reporter, single_step
│   └── cli.py               # Typer CLI entry point (`tb-eval`)
├── tests/                   # 80 pytest unit tests (mocked Docker & LLM)
└── PROJECT_SPEC.md          # Detailed architecture specification
```
