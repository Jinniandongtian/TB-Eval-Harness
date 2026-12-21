"""Unified CLI entry point for tb-eval-harness (Milestone 1: `oracle`, Milestone 2: `run`)."""

from __future__ import annotations

import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import typer
import yaml
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from tb_eval import __version__
from tb_eval.agents.adapters.mini_swe_agent import MiniSweAgentAdapter
from tb_eval.agents.base import BaseExternalAgent, BaseStepAgent
from tb_eval.agents.llm_client import (
    LLMClientError,
    OpenAICompatibleClient,
    load_model_config,
)
from tb_eval.agents.whitebox_bash import WhiteboxBashAgent
from tb_eval.harness.engine import EvalEngine
from tb_eval.harness.trace_store import TraceStore
from tb_eval.pipeline.attributor import AttributionMode, attribute_run
from tb_eval.pipeline.calibration import evaluate_calibration, export_calibration_set
from tb_eval.pipeline.parser import parse_run
from tb_eval.pipeline.reporter import compare_runs, generate_run_report
from tb_eval.pipeline.single_step import (
    export_single_step_set,
    load_single_step_cases,
    run_single_step_eval,
)
from tb_eval.sandbox.docker_runner import DockerSandboxRunner, SandboxError
from tb_eval.sandbox.verifier import DeterministicContainerVerifier
from tb_eval.schemas import (
    OracleRunReport,
    OracleTaskResult,
    SandboxConfig,
    TrialTrace,
)
from tb_eval.task_loader import TaskLoadError, TaskLoader

app = typer.Typer(
    name="tb-eval",
    help="Independent Terminal-Bench evaluation harness and trace diagnostic pipeline.",
    no_args_is_help=True,
)
calibrate_app = typer.Typer(
    name="calibrate",
    help="Export human calibration sets and compute LLM-judge agreement / Cohen's kappa.",
    no_args_is_help=True,
)
single_step_app = typer.Typer(
    name="single-step",
    help="Export Single-Step regression datasets from traces and run container-free fast evals.",
    no_args_is_help=True,
)
app.add_typer(calibrate_app, name="calibrate")
app.add_typer(single_step_app, name="single-step")
console = Console()

_SAFE_ID_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"tb-eval {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        callback=_version_callback,
        is_eager=True,
        help="Show tb-eval version and exit.",
    ),
) -> None:
    """Independent Terminal-Bench evaluation harness and trace diagnostic pipeline."""


def _load_eval_yaml(config_path: Optional[Path]) -> Dict[str, Any]:
    if config_path is None:
        return {}
    if not config_path.is_file():
        raise typer.BadParameter(f"Config file not found: {config_path}")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    return raw if isinstance(raw, dict) else {}


def _load_sandbox_config(
    config_path: Optional[Path], *, prefer_prebuilt: Optional[bool] = None
) -> SandboxConfig:
    raw = _load_eval_yaml(config_path)
    sandbox_section = raw.get("sandbox", raw) if isinstance(raw, dict) else {}
    cfg = SandboxConfig.model_validate(sandbox_section)
    if prefer_prebuilt is not None:
        cfg = cfg.model_copy(update={"prefer_prebuilt_image": prefer_prebuilt})
    return cfg


def _merge_task_ids(
    task_ids: Optional[List[str]], tasks_file: Optional[Path]
) -> Optional[List[str]]:
    merged: List[str] = list(task_ids or [])
    if tasks_file is not None:
        if not tasks_file.is_file():
            raise typer.BadParameter(f"Tasks file not found: {tasks_file}")
        for raw_line in tasks_file.read_text(encoding="utf-8").splitlines():
            clean = raw_line.split("#", 1)[0].strip()
            if clean and clean not in merged:
                merged.append(clean)
    return merged or None


def _default_run_id(scaffold: str, model_name: str) -> str:
    safe_model = _SAFE_ID_RE.sub("-", model_name).strip("-").lower() or "model"
    safe_scaffold = _SAFE_ID_RE.sub("-", scaffold).strip("-").lower() or "v1"
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"run_{safe_scaffold}_{safe_model}_{ts}"


def _render_oracle_table(report: OracleRunReport) -> Table:
    table = Table(title="Oracle Sanity Check Results", show_lines=False)
    table.add_column("Task ID", style="cyan", no_wrap=True)
    table.add_column("Format", style="dim")
    table.add_column("Status", justify="center")
    table.add_column("Solve Exit", justify="right")
    table.add_column("Verify Exit", justify="right")
    table.add_column("Reward", justify="right")
    table.add_column("Build (s)", justify="right")
    table.add_column("Solve (s)", justify="right")
    table.add_column("Verify (s)", justify="right")
    table.add_column("Total (s)", justify="right")

    for res in report.results:
        if res.error:
            status = "[bold yellow]ERROR[/bold yellow]"
        elif res.passed:
            status = "[bold green]PASS[/bold green]"
        else:
            status = "[bold red]FAIL[/bold red]"

        solve_exit = (
            "TIMEOUT"
            if res.solution_timed_out
            else ("-" if res.solution_exit_code is None else str(res.solution_exit_code))
        )
        verify_exit = (
            "-" if res.outcome is None else str(res.outcome.verifier_exit_code)
        )
        reward_str = (
            "-"
            if (res.outcome is None or res.outcome.reward is None)
            else f"{res.outcome.reward:.2f}"
        )

        table.add_row(
            res.task_id,
            res.format_version,
            status,
            solve_exit,
            verify_exit,
            reward_str,
            f"{res.build_time_s:.1f}",
            f"{res.solution_time_s:.1f}",
            f"{res.verify_time_s:.1f}",
            f"{res.total_time_s:.1f}",
        )

    return table


def _render_run_table(traces: List[TrialTrace], run_id: str) -> Table:
    table = Table(title=f"Evaluation Run Results ({run_id})", show_lines=False)
    table.add_column("Task ID", style="cyan", no_wrap=True)
    table.add_column("Trial", justify="right")
    table.add_column("Status", justify="center")
    table.add_column("Steps", justify="right")
    table.add_column("Parse Err", justify="right")
    table.add_column("Termination", style="dim")
    table.add_column("Tokens (P/C)", justify="right")
    table.add_column("Cost ($)", justify="right")
    table.add_column("Time (s)", justify="right")

    for trace in traces:
        term = trace.outcome.termination_reason
        if term == "infra_error":
            status = "[bold yellow]INFRA[/bold yellow]"
        elif trace.outcome.resolved:
            status = "[bold green]PASS[/bold green]"
        else:
            status = "[bold red]FAIL[/bold red]"

        parse_errs = sum(1 for s in trace.steps if s.parse_error)
        tokens_str = f"{trace.total_prompt_tokens}/{trace.total_completion_tokens}"
        cost_str = f"${trace.estimated_cost_usd:.4f}"

        table.add_row(
            trace.task_id,
            str(trace.trial_idx),
            status,
            str(len(trace.steps)),
            str(parse_errs),
            term,
            tokens_str,
            cost_str,
            f"{trace.wall_time_s:.1f}",
        )

    return table


@app.command("oracle")
def oracle_cmd(
    tasks_dir: Path = typer.Option(
        ...,
        "--tasks-dir",
        "-t",
        help="Path to a Terminal-Bench tasks parent directory or a single task directory.",
    ),
    task_id: Optional[List[str]] = typer.Option(
        None,
        "--task-id",
        help="Optional task_id(s) to run (repeatable).",
    ),
    tasks_file: Optional[Path] = typer.Option(
        None,
        "--tasks-file",
        help="Optional text file listing one task_id per line (supports # comments).",
    ),
    difficulty: Optional[List[str]] = typer.Option(
        None,
        "--difficulty",
        help="Optional difficulty filter (repeatable).",
    ),
    category: Optional[List[str]] = typer.Option(
        None,
        "--category",
        help="Optional category filter (repeatable).",
    ),
    config: Optional[Path] = typer.Option(
        None,
        "--config",
        "-c",
        help="Optional YAML config file (e.g., configs/eval_default.yaml).",
    ),
    prefer_prebuilt: Optional[bool] = typer.Option(
        None,
        "--prefer-prebuilt/--build-local",
        help="Prefer pulling task's configured docker_image instead of building Dockerfile.",
    ),
    nocache: bool = typer.Option(
        False,
        "--no-cache",
        help="Disable Docker build cache when building task images.",
    ),
    remove_images: bool = typer.Option(
        False,
        "--remove-images",
        help="Remove built task Docker images after each Oracle check.",
    ),
    concurrency: int = typer.Option(
        1,
        "--concurrency",
        "-j",
        min=1,
        help="Number of tasks to run Oracle verification on concurrently.",
    ),
    output: Optional[Path] = typer.Option(
        None,
        "--output",
        "-o",
        help="Optional path to save JSON Oracle run report.",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Print verifier stdout/stderr for failed tasks.",
    ),
) -> None:
    """Run Oracle reference solutions (`solve.sh`) against container tests for infrastructure sanity checks."""
    sandbox_cfg = _load_sandbox_config(config, prefer_prebuilt=prefer_prebuilt)
    loader = TaskLoader(
        default_timeout_sec=sandbox_cfg.default_task_timeout_sec,
        default_verifier_timeout_sec=sandbox_cfg.default_verifier_timeout_sec,
        default_build_timeout_sec=sandbox_cfg.default_build_timeout_sec,
    )

    effective_task_ids = _merge_task_ids(task_id, tasks_file)
    try:
        tasks = loader.load_tasks(
            tasks_dir,
            task_ids=effective_task_ids,
            difficulties=difficulty,
            categories=category,
        )
    except TaskLoadError as exc:
        console.print(f"[bold red]Task load error:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc

    if not tasks:
        console.print(
            f"[bold yellow]No matching Terminal-Bench tasks found in {tasks_dir}[/bold yellow]"
        )
        raise typer.Exit(code=2)

    console.print(
        Panel.fit(
            f"Running Oracle sanity check on [bold]{len(tasks)}[/bold] task(s) from [cyan]{tasks_dir}[/cyan]",
            title="tb-eval oracle",
        )
    )

    runner = DockerSandboxRunner(config=sandbox_cfg)
    verifier = DeterministicContainerVerifier()

    # Fail fast with a clear message if Docker daemon is unreachable.
    try:
        _ = runner.client
    except SandboxError as exc:
        console.print(f"[bold red]Sandbox connection error:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc

    results_by_id: Dict[str, OracleTaskResult] = {}
    print_lock = threading.Lock()
    done_count = 0

    def _run_one(task: Any) -> OracleTaskResult:
        nonlocal done_count
        res = runner.run_oracle(
            task,
            verifier=verifier,
            nocache=nocache,
            remove_image=remove_images,
        )
        with print_lock:
            done_count += 1
            header = (
                f"[{done_count}/{len(tasks)}] [cyan]{task.task_id}[/cyan] "
                f"(format={task.format_version}, timeout={task.timeout_sec}s)"
            )
            if res.error:
                console.print(f"{header} -> [bold yellow]ERROR[/bold yellow]: {res.error}")
            elif res.passed:
                console.print(f"{header} -> [bold green]PASS[/bold green] ({res.total_time_s:.1f}s)")
            else:
                console.print(
                    f"{header} -> [bold red]FAIL[/bold red] "
                    f"(solve_exit={res.solution_exit_code}, "
                    f"verify_exit={res.outcome.verifier_exit_code if res.outcome else '-'})"
                )
                if verbose and res.outcome:
                    if res.outcome.verifier_stdout:
                        console.print(
                            f"[dim]--- verifier stdout ---\n{res.outcome.verifier_stdout}[/dim]"
                        )
                    if res.outcome.verifier_stderr:
                        console.print(
                            f"[dim]--- verifier stderr ---\n{res.outcome.verifier_stderr}[/dim]"
                        )
        return res

    if concurrency <= 1 or len(tasks) <= 1:
        for task in tasks:
            res = _run_one(task)
            results_by_id[task.task_id] = res
    else:
        with ThreadPoolExecutor(max_workers=min(concurrency, len(tasks))) as pool:
            futures = {pool.submit(_run_one, task): task.task_id for task in tasks}
            for fut in as_completed(futures):
                res = fut.result()
                results_by_id[res.task_id] = res

    results: List[OracleTaskResult] = [results_by_id[t.task_id] for t in tasks]

    passed_count = sum(1 for r in results if r.passed)
    error_count = sum(1 for r in results if r.error is not None)
    failed_count = len(results) - passed_count - error_count
    pass_rate = passed_count / len(results) if results else 0.0

    report = OracleRunReport(
        tasks_dir=str(tasks_dir.resolve()),
        total_tasks=len(results),
        passed_tasks=passed_count,
        failed_tasks=failed_count,
        error_tasks=error_count,
        pass_rate=round(pass_rate, 4),
        results=results,
    )

    console.print()
    console.print(_render_oracle_table(report))
    summary_style = "bold green" if passed_count == len(results) else "bold red"
    console.print(
        f"[{summary_style}]Oracle Summary: {passed_count}/{len(results)} passed "
        f"({pass_rate * 100:.1f}%), {failed_count} failed, {error_count} error(s)[/{summary_style}]"
    )

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        console.print(f"Saved JSON report to [cyan]{output}[/cyan]")

    if passed_count != len(results):
        raise typer.Exit(code=1)


@app.command("run")
def run_cmd(
    tasks_dir: Path = typer.Option(
        ...,
        "--tasks-dir",
        "-t",
        help="Path to a Terminal-Bench tasks parent directory or a single task directory.",
    ),
    model: str = typer.Option(
        ...,
        "--model",
        "-m",
        help="Model key from configs/models.yaml (e.g., deepseek-chat, qwen2.5-coder-32b) or OpenAI-compatible model ID.",
    ),
    task_id: Optional[List[str]] = typer.Option(
        None,
        "--task-id",
        help="Optional task_id(s) to run (repeatable).",
    ),
    tasks_file: Optional[Path] = typer.Option(
        None,
        "--tasks-file",
        help="Optional text file listing one task_id per line (supports # comments).",
    ),
    difficulty: Optional[List[str]] = typer.Option(
        None,
        "--difficulty",
        help="Optional difficulty filter (repeatable).",
    ),
    category: Optional[List[str]] = typer.Option(
        None,
        "--category",
        help="Optional category filter (repeatable).",
    ),
    agent_type: str = typer.Option(
        "whitebox_bash",
        "--agent",
        help="Agent implementation to evaluate: 'whitebox_bash' or 'mini-swe-agent'.",
    ),
    scaffold: str = typer.Option(
        "v1",
        "--scaffold",
        help="Whitebox agent scaffold version (used when --agent whitebox_bash).",
    ),
    miniswe_backend: str = typer.Option(
        "protocol",
        "--miniswe-backend",
        help="Backend for --agent mini-swe-agent: 'protocol' (built-in), 'native', or 'auto'.",
    ),
    trials: int = typer.Option(
        1,
        "--trials",
        min=1,
        help="Number of independent trials per task (for pass^k stability analysis).",
    ),
    max_steps: int = typer.Option(
        30,
        "--max-steps",
        min=1,
        help="Hard cutoff on maximum agent tool-calling steps per trial.",
    ),
    concurrency: int = typer.Option(
        1,
        "--concurrency",
        "-j",
        min=1,
        help="Number of concurrent trials to execute in parallel.",
    ),
    run_id: Optional[str] = typer.Option(
        None,
        "--run-id",
        help="Unique run identifier under runs/<run_id>. Auto-generated if omitted.",
    ),
    runs_dir: Path = typer.Option(
        Path("runs"),
        "--runs-dir",
        help="Root directory where run outputs (config_snapshot.json, traces.jsonl) are stored.",
    ),
    resume: bool = typer.Option(
        False,
        "--resume",
        help="Resume an existing --run-id, skipping completed (task_id, trial_idx) pairs.",
    ),
    models_config: Optional[Path] = typer.Option(
        Path("configs/models.yaml"),
        "--models-config",
        help="Path to models.yaml configuration file.",
    ),
    config: Optional[Path] = typer.Option(
        None,
        "--config",
        "-c",
        help="Optional YAML config file (e.g., configs/eval_default.yaml).",
    ),
    temperature: Optional[float] = typer.Option(
        None,
        "--temperature",
        help="Optional temperature override for the model.",
    ),
    prefer_prebuilt: Optional[bool] = typer.Option(
        None,
        "--prefer-prebuilt/--build-local",
        help="Prefer pulling task's configured docker_image instead of building Dockerfile.",
    ),
    nocache: bool = typer.Option(
        False,
        "--no-cache",
        help="Disable Docker build cache when building task images.",
    ),
) -> None:
    """Run WhiteboxBashAgent across Terminal-Bench tasks and persist full TrialTraces."""
    if resume and not run_id:
        console.print("[bold red]Error:[/bold red] --resume requires an explicit --run-id.")
        raise typer.Exit(code=2)

    sandbox_cfg = _load_sandbox_config(config, prefer_prebuilt=prefer_prebuilt)
    loader = TaskLoader(
        default_timeout_sec=sandbox_cfg.default_task_timeout_sec,
        default_verifier_timeout_sec=sandbox_cfg.default_verifier_timeout_sec,
        default_build_timeout_sec=sandbox_cfg.default_build_timeout_sec,
    )

    effective_task_ids = _merge_task_ids(task_id, tasks_file)
    try:
        tasks = loader.load_tasks(
            tasks_dir,
            task_ids=effective_task_ids,
            difficulties=difficulty,
            categories=category,
        )
    except TaskLoadError as exc:
        console.print(f"[bold red]Task load error:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc

    if not tasks:
        console.print(
            f"[bold yellow]No matching Terminal-Bench tasks found in {tasks_dir}[/bold yellow]"
        )
        raise typer.Exit(code=2)

    model_cfg = load_model_config(
        model,
        models_yaml_path=models_config,
        temperature_override=temperature,
    )
    llm_client = OpenAICompatibleClient(model_cfg)

    agent: BaseStepAgent | BaseExternalAgent
    normalized_agent_type = agent_type.strip().lower().replace("_", "-")
    try:
        if normalized_agent_type == "whitebox-bash":
            agent = WhiteboxBashAgent(llm_client=llm_client, scaffold_version=scaffold)
        elif normalized_agent_type == "mini-swe-agent":
            if miniswe_backend not in ("protocol", "native", "auto"):
                raise ValueError(
                    f"Unsupported --miniswe-backend '{miniswe_backend}'. Use 'protocol', 'native', or 'auto'."
                )
            agent = MiniSweAgentAdapter(
                llm_client=llm_client,
                backend=miniswe_backend,  # type: ignore[arg-type]
            )
        else:
            raise ValueError(
                f"Unsupported --agent '{agent_type}'. Supported agents: 'whitebox_bash', 'mini-swe-agent'."
            )
    except ValueError as exc:
        console.print(f"[bold red]Agent configuration error:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc

    # Validate LLM API key & Docker daemon upfront before spinning up workers.
    try:
        _ = llm_client.client
    except LLMClientError as exc:
        console.print(f"[bold red]LLM configuration error:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc

    runner = DockerSandboxRunner(config=sandbox_cfg)
    try:
        _ = runner.client
    except SandboxError as exc:
        console.print(f"[bold red]Sandbox connection error:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc

    effective_run_id = run_id or _default_run_id(agent.scaffold_version, model_cfg.name)
    trace_store = TraceStore(runs_dir=runs_dir, run_id=effective_run_id)
    verifier = DeterministicContainerVerifier()
    engine = EvalEngine(sandbox_runner=runner, verifier=verifier)

    total_planned = len(tasks) * trials
    already_done = len(trace_store.completed_keys()) if resume else 0

    console.print(
        Panel.fit(
            f"Run ID: [bold cyan]{effective_run_id}[/bold cyan]\n"
            f"Tasks: [bold]{len(tasks)}[/bold] x [bold]{trials}[/bold] trial(s) = "
            f"[bold]{total_planned}[/bold] total (resumed: {already_done})\n"
            f"Agent: [bold]{agent.name}@{agent.scaffold_version}[/bold] | "
            f"Model: [bold]{model_cfg.name}[/bold] ({model_cfg.model_id})\n"
            f"Budget: max_steps={max_steps}, concurrency={concurrency}, prompt_hash={agent.prompt_hash[:12]}",
            title="tb-eval run",
        )
    )

    def _on_complete(trace: TrialTrace, done: int, total: int) -> None:
        if trace.outcome.termination_reason == "infra_error":
            badge = "[bold yellow]INFRA[/bold yellow]"
        elif trace.outcome.resolved:
            badge = "[bold green]PASS[/bold green]"
        else:
            badge = "[bold red]FAIL[/bold red]"
        console.print(
            f"[{done}/{total}] [cyan]{trace.task_id}[/cyan] (trial={trace.trial_idx}) "
            f"-> {badge} | steps={len(trace.steps)} | term={trace.outcome.termination_reason} "
            f"| cost=${trace.estimated_cost_usd:.4f} | {trace.wall_time_s:.1f}s"
        )

    try:
        traces = engine.run(
            tasks=tasks,
            agent=agent,
            model_config=model_cfg,
            trace_store=trace_store,
            max_steps=max_steps,
            num_trials=trials,
            concurrency=concurrency,
            resume=resume,
            tasks_dir=str(tasks_dir.resolve()),
            nocache=nocache,
            on_trial_complete=_on_complete,
        )
    except ValueError as exc:
        console.print(f"[bold red]Run error:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc

    console.print()
    console.print(_render_run_table(traces, effective_run_id))

    resolved_count = sum(1 for t in traces if t.outcome.resolved)
    infra_count = sum(1 for t in traces if t.outcome.termination_reason == "infra_error")
    total_count = len(traces)
    resolved_rate = (resolved_count / total_count * 100.0) if total_count else 0.0
    avg_steps = (sum(len(t.steps) for t in traces) / total_count) if total_count else 0.0
    total_prompt = sum(t.total_prompt_tokens for t in traces)
    total_completion = sum(t.total_completion_tokens for t in traces)
    total_cost = sum(t.estimated_cost_usd for t in traces)

    console.print(
        f"[bold]Summary:[/bold] Resolved {resolved_count}/{total_count} ({resolved_rate:.1f}%), "
        f"Infra errors: {infra_count}, Avg steps: {avg_steps:.1f}, "
        f"Tokens: {total_prompt} prompt / {total_completion} completion, "
        f"Est. cost: [bold]${total_cost:.4f}[/bold]"
    )
    console.print(f"Traces saved to: [cyan]{trace_store.traces_path}[/cyan]")
    console.print(f"Snapshot saved to: [cyan]{trace_store.snapshot_path}[/cyan]")


@app.command("analyze")
def analyze_cmd(
    run_id: str = typer.Option(
        ...,
        "--run-id",
        help="Run identifier under runs/<run_id> to parse, attribute, and report.",
    ),
    runs_dir: Path = typer.Option(
        Path("runs"),
        "--runs-dir",
        help="Root directory containing evaluation runs.",
    ),
    judge_model: Optional[str] = typer.Option(
        None,
        "--judge-model",
        help="Model key from configs/models.yaml (or OpenAI-compatible model ID) for Level 2 LLM judge.",
    ),
    models_config: Optional[Path] = typer.Option(
        Path("configs/models.yaml"),
        "--models-config",
        help="Path to models.yaml configuration file.",
    ),
    attribution_mode: str = typer.Option(
        "all_at_once",
        "--attribution-mode",
        help="Level 2 error localization strategy: 'all_at_once' or 'binary_search'.",
    ),
    llm_on_all_failures: bool = typer.Option(
        False,
        "--llm-on-all-failures",
        help="Also invoke Level 2 LLM judge on loop/budget/parse failures (except infra_error).",
    ),
    skip_llm: bool = typer.Option(
        False,
        "--skip-llm",
        help="Run strictly offline deterministic parsing + Level 1 rules with zero LLM API calls.",
    ),
    attributions_output: Optional[Path] = typer.Option(
        None,
        "--attributions-output",
        "-a",
        help="Optional custom output path for Stage 3 attributions JSONL (avoids overwriting attributions.jsonl).",
    ),
) -> None:
    """Run Stage 2 parsing, Stage 3 two-level attribution, and Stage 4-A report generation."""
    if attribution_mode not in ("all_at_once", "binary_search"):
        console.print(
            "[bold red]Error:[/bold red] --attribution-mode must be 'all_at_once' or 'binary_search'."
        )
        raise typer.Exit(code=2)

    store = TraceStore(runs_dir=runs_dir, run_id=run_id)
    if not store.traces_path.is_file():
        console.print(f"[bold red]Error:[/bold red] Traces not found at {store.traces_path}")
        raise typer.Exit(code=2)

    llm_client: Optional[OpenAICompatibleClient] = None
    if not skip_llm:
        if not judge_model:
            console.print(
                "[bold red]Error:[/bold red] Provide --judge-model for Level 2 LLM attribution, "
                "or pass --skip-llm for offline rule-only analysis."
            )
            raise typer.Exit(code=2)
        judge_cfg = load_model_config(judge_model, models_yaml_path=models_config)
        llm_client = OpenAICompatibleClient(judge_cfg)
        try:
            _ = llm_client.client
        except LLMClientError as exc:
            console.print(f"[bold red]Judge LLM configuration error:[/bold red] {exc}")
            raise typer.Exit(code=2) from exc

    console.print(
        Panel.fit(
            f"Run ID: [bold cyan]{run_id}[/bold cyan]\n"
            f"Mode: [bold]{'offline (--skip-llm)' if skip_llm else f'LLM ({judge_model}, {attribution_mode})'}[/bold]",
            title="tb-eval analyze",
        )
    )

    parsed_metrics, parsed_path = parse_run(runs_dir=runs_dir, run_id=run_id)
    console.print(
        f"[green]Stage 2 complete:[/green] parsed {len(parsed_metrics)} trace(s) -> [cyan]{parsed_path}[/cyan]"
    )

    mode_typed: AttributionMode = (
        "binary_search" if attribution_mode == "binary_search" else "all_at_once"
    )
    attributions, attr_path = attribute_run(
        runs_dir=runs_dir,
        run_id=run_id,
        llm_client=llm_client,
        attribution_mode=mode_typed,
        llm_on_all_failures=llm_on_all_failures,
        skip_llm=skip_llm,
        output_path=attributions_output,
    )
    console.print(
        f"[green]Stage 3 complete:[/green] attributed {len(attributions)} trace(s) -> [cyan]{attr_path}[/cyan]"
    )

    summary, summary_path, report_path = generate_run_report(
        runs_dir=runs_dir, run_id=run_id, attributions_path=attr_path
    )
    console.print(
        f"[green]Stage 4-A complete:[/green] report -> [cyan]{report_path}[/cyan] "
        f"(summary -> [cyan]{summary_path}[/cyan])"
    )

    table = Table(title=f"Analysis Summary ({run_id})", show_lines=False)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")
    table.add_row(
        "Resolved Rate (Full / Effective)",
        f"{summary.resolved_rate * 100:.1f}% / {summary.effective_resolved_rate * 100:.1f}%",
    )
    table.add_row("Avg / Median Steps", f"{summary.avg_steps:.2f} / {summary.median_steps:.1f}")
    table.add_row("Verify-Before-Finish Rate", f"{summary.verify_before_finish_rate * 100:.1f}%")
    table.add_row("Infinite Loop Rate", f"{summary.loop_rate * 100:.1f}%")
    table.add_row("Avg Process Score (0-1)", f"{summary.avg_process_score:.2f}")
    table.add_row(
        "Avg Cost / Trial (Total)",
        f"${summary.avg_cost_per_trial_usd:.4f} (${summary.total_cost_usd:.4f})",
    )
    if summary.total_judge_cost_usd > 0:
        table.add_row("Judge Attribution Cost", f"${summary.total_judge_cost_usd:.4f}")
    console.print()
    console.print(table)


@calibrate_app.command("export")
def calibrate_export_cmd(
    run_id: str = typer.Option(..., "--run-id", help="Run ID to export calibration samples from."),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        help="Destination JSONL file (e.g., data/calibration/<run_id>.jsonl).",
    ),
    runs_dir: Path = typer.Option(Path("runs"), "--runs-dir", help="Root runs directory."),
    blind: bool = typer.Option(
        False,
        "--blind",
        help="Hide judge predictions in exported JSONL to prevent annotator anchoring bias.",
    ),
    include_passed: bool = typer.Option(
        False,
        "--include-passed",
        help="Include passed traces in addition to failed traces.",
    ),
    max_items: Optional[int] = typer.Option(
        None,
        "--max-items",
        min=1,
        help="Optional cap on exported items (deterministic random sample).",
    ),
    seed: int = typer.Option(42, "--seed", help="Random seed used when sampling with --max-items."),
) -> None:
    """Export failed/sampled traces to a human-readable JSONL file for manual annotation."""
    store = TraceStore(runs_dir=runs_dir, run_id=run_id)
    if not store.traces_path.is_file():
        console.print(f"[bold red]Error:[/bold red] Traces not found at {store.traces_path}")
        raise typer.Exit(code=2)

    items, out_path = export_calibration_set(
        runs_dir=runs_dir,
        run_id=run_id,
        output_path=output,
        blind=blind,
        include_passed=include_passed,
        max_items=max_items,
        seed=seed,
    )
    console.print(
        f"Exported [bold]{len(items)}[/bold] calibration item(s) "
        f"(blind={blind}) to [cyan]{out_path}[/cyan]"
    )


@calibrate_app.command("score")
def calibrate_score_cmd(
    input_path: Path = typer.Option(
        ...,
        "--input",
        "-i",
        help="Path to human-annotated calibration JSONL file.",
    ),
    runs_dir: Path = typer.Option(
        Path("runs"),
        "--runs-dir",
        help="Runs directory used to look up judge predictions for --blind exported files.",
    ),
    attributions: Optional[Path] = typer.Option(
        None,
        "--attributions",
        "-a",
        help="Optional explicit attributions JSONL file to score against (e.g., all_at_once vs binary_search).",
    ),
    output: Optional[Path] = typer.Option(
        None,
        "--output",
        "-o",
        help="Optional path to save CalibrationReport JSON.",
    ),
) -> None:
    """Score human annotations against LLM judge outputs (Agreement, Cohen's kappa, step accuracy, judge cost)."""
    try:
        report = evaluate_calibration(
            input_path, runs_dir=runs_dir, attributions_path=attributions
        )
    except (FileNotFoundError, ValueError) as exc:
        console.print(f"[bold red]Calibration error:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc

    table = Table(title="Human vs. Judge Calibration Report")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")
    table.add_row("Annotated / Total Items", f"{report.annotated_items} / {report.total_items}")
    table.add_row("Exact Category Agreement", f"{report.exact_category_agreement * 100:.2f}%")
    table.add_row(
        "Cohen's Kappa",
        f"{report.cohens_kappa:.4f}" if report.cohens_kappa is not None else "N/A",
    )
    table.add_row(
        "Decisive Step Exact Acc",
        f"{report.step_exact_accuracy * 100:.2f}%"
        if report.step_exact_accuracy is not None
        else "N/A",
    )
    table.add_row(
        "Decisive Step ±1 Acc",
        f"{report.step_within_1_accuracy * 100:.2f}%"
        if report.step_within_1_accuracy is not None
        else "N/A",
    )
    table.add_row(
        "Avg Judge Cost / Trace",
        f"${report.avg_judge_cost_usd:.6f}"
        if report.avg_judge_cost_usd is not None
        else "N/A",
    )
    table.add_row(
        "Avg Judge Tokens / Trace",
        f"{report.avg_judge_tokens:.1f}"
        if report.avg_judge_tokens is not None
        else "N/A",
    )
    table.add_row(
        "Avg Binary Search Rounds",
        f"{report.avg_binary_search_rounds:.2f}"
        if report.avg_binary_search_rounds is not None
        else "N/A",
    )
    table.add_row(
        "Avg Judge Latency (ms)",
        f"{report.avg_judge_latency_ms:.1f}"
        if report.avg_judge_latency_ms is not None
        else "N/A",
    )
    table.add_row("Disagreements", str(len(report.disagreements)))
    console.print(table)

    if report.disagreements:
        d_table = Table(title="Disagreement Details (for Rubric Iteration)")
        d_table.add_column("Task ID", style="cyan")
        d_table.add_column("Human Cat")
        d_table.add_column("Judge Cat")
        d_table.add_column("H Step", justify="right")
        d_table.add_column("J Step", justify="right")
        for d in report.disagreements:
            d_table.add_row(
                str(d["task_id"]),
                str(d["human_category"]),
                str(d["judge_category"]),
                str(d["human_decisive_step"]) if d["human_decisive_step"] is not None else "-",
                str(d["judge_decisive_step"]) if d["judge_decisive_step"] is not None else "-",
            )
        console.print(d_table)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
        console.print(f"Saved calibration report to [cyan]{output}[/cyan]")


@app.command("compare")
def compare_cmd(
    run_id: List[str] = typer.Option(
        ...,
        "--run-id",
        help="Run IDs to compare side-by-side (pass at least 2; first is baseline).",
    ),
    runs_dir: Path = typer.Option(Path("runs"), "--runs-dir", help="Root runs directory."),
    output: Optional[Path] = typer.Option(
        None,
        "--output",
        "-o",
        help="Optional path to save Markdown comparison report.",
    ),
) -> None:
    """Compare multiple evaluation runs side-by-side and highlight FAIL->PASS / PASS->FAIL diffs."""
    if len(run_id) < 2:
        console.print("[bold red]Error:[/bold red] Pass at least two --run-id flags to compare.")
        raise typer.Exit(code=2)

    for rid in run_id:
        store = TraceStore(runs_dir=runs_dir, run_id=rid)
        if not store.traces_path.is_file():
            console.print(f"[bold red]Error:[/bold red] Traces not found for run '{rid}' at {store.traces_path}")
            raise typer.Exit(code=2)

    report, markdown = compare_runs(run_id, runs_dir=runs_dir)

    table = Table(title="Multi-Run Comparison")
    table.add_column("Run ID", style="cyan")
    table.add_column("Agent@Scaffold")
    table.add_column("Model")
    table.add_column("Resolved", justify="right")
    table.add_column("Avg Steps", justify="right")
    table.add_column("Verify %", justify="right")
    table.add_column("Proc Score", justify="right")
    table.add_column("Avg Cost", justify="right")

    for s in report.summaries:
        table.add_row(
            s.run_id,
            f"{s.agent_name}@{s.scaffold_version}",
            s.model_name,
            f"{s.resolved_rate * 100:.1f}% ({s.resolved_trials}/{s.total_trials})",
            f"{s.avg_steps:.2f}",
            f"{s.verify_before_finish_rate * 100:.1f}%",
            f"{s.avg_process_score:.2f}",
            f"${s.avg_cost_per_trial_usd:.4f}",
        )
    console.print(table)

    for diff in report.pairwise_diffs:
        console.print(
            f"\n[bold]{diff.baseline_run_id} -> {diff.candidate_run_id}[/bold] "
            f"(common={diff.common_tasks}, ΔResolved={diff.delta_resolved_rate * 100:+.1f}%, "
            f"ΔSteps={diff.delta_avg_steps:+.2f})"
        )
        console.print(
            f"  [green]Fixes (FAIL->PASS):[/green] {', '.join(diff.improvements) or '(none)'}"
        )
        console.print(
            f"  [red]Regressions (PASS->FAIL):[/red] {', '.join(diff.regressions) or '(none)'}"
        )

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(markdown, encoding="utf-8")
        console.print(f"\nSaved comparison report to [cyan]{output}[/cyan]")


@single_step_app.command("export")
def single_step_export_cmd(
    run_id: List[str] = typer.Option(
        ...,
        "--run-id",
        help="Source run_id(s) under runs/<run_id> to extract regression cases from (repeatable).",
    ),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        help="Destination JSONL path (e.g., data/single_step_sets/v1_regression.jsonl).",
    ),
    runs_dir: Path = typer.Option(Path("runs"), "--runs-dir", help="Root runs directory."),
    constraint: Optional[List[str]] = typer.Option(
        None,
        "--constraint",
        help="Optional filter on expected_constraint (e.g., valid_tool_call, avoid_loop_repeat).",
    ),
    max_cases: Optional[int] = typer.Option(
        None,
        "--max-cases",
        min=1,
        help="Optional cap on number of exported regression cases.",
    ),
) -> None:
    """Extract container-free Single-Step regression cases from historical execution traces."""
    for rid in run_id:
        store = TraceStore(runs_dir=runs_dir, run_id=rid)
        if not store.traces_path.is_file():
            console.print(
                f"[bold red]Error:[/bold red] Traces not found for run '{rid}' at {store.traces_path}"
            )
            raise typer.Exit(code=2)

    cases, out_path = export_single_step_set(
        runs_dir=runs_dir,
        run_ids=run_id,
        output_path=output,
        constraints=constraint,
        max_cases=max_cases,
    )

    counts: Dict[str, int] = {}
    for c in cases:
        counts[c.expected_constraint] = counts.get(c.expected_constraint, 0) + 1

    table = Table(title=f"Exported Single-Step Regression Set ({len(cases)} cases)")
    table.add_column("Constraint", style="cyan")
    table.add_column("Cases", justify="right")
    for cname, cnt in sorted(counts.items()):
        table.add_row(cname, str(cnt))
    console.print(table)
    console.print(f"Saved Single-Step dataset to [cyan]{out_path}[/cyan]")


@single_step_app.command("run")
def single_step_run_cmd(
    dataset: Path = typer.Option(
        ...,
        "--dataset",
        "-d",
        help="Path to Single-Step JSONL regression dataset.",
    ),
    model: str = typer.Option(
        ...,
        "--model",
        "-m",
        help="Model key from configs/models.yaml or OpenAI-compatible model ID.",
    ),
    scaffold: str = typer.Option(
        "v1",
        "--scaffold",
        help="WhiteboxBashAgent scaffold version to test.",
    ),
    concurrency: int = typer.Option(
        4,
        "--concurrency",
        "-j",
        min=1,
        help="Number of single-step LLM evaluations to run concurrently.",
    ),
    models_config: Optional[Path] = typer.Option(
        Path("configs/models.yaml"),
        "--models-config",
        help="Path to models.yaml configuration file.",
    ),
    temperature: Optional[float] = typer.Option(
        None,
        "--temperature",
        help="Optional temperature override.",
    ),
    keep_system_prompt: bool = typer.Option(
        False,
        "--keep-system-prompt",
        help="Keep the original historical system prompt instead of injecting the candidate agent's prompt.",
    ),
    strip_reasoning: bool = typer.Option(
        False,
        "--strip-reasoning",
        help="Strip historical `reasoning_content` fields (off by default for thinking-mode APIs like DeepSeek).",
    ),
    output: Optional[Path] = typer.Option(
        None,
        "--output",
        "-o",
        help="Optional path to save SingleStepEvalReport JSON.",
    ),
) -> None:
    """Run container-free Single-Step regression cases directly against a whitebox BaseStepAgent."""
    try:
        cases = load_single_step_cases(dataset)
    except FileNotFoundError as exc:
        console.print(f"[bold red]Dataset error:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc

    if not cases:
        console.print(f"[bold yellow]No single-step cases found in {dataset}[/bold yellow]")
        raise typer.Exit(code=2)

    model_cfg = load_model_config(
        model,
        models_yaml_path=models_config,
        temperature_override=temperature,
    )
    llm_client = OpenAICompatibleClient(model_cfg)
    try:
        agent = WhiteboxBashAgent(llm_client=llm_client, scaffold_version=scaffold)
        _ = llm_client.client
    except (ValueError, LLMClientError) as exc:
        console.print(f"[bold red]Configuration error:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc

    console.print(
        Panel.fit(
            f"Dataset: [cyan]{dataset}[/cyan] ([bold]{len(cases)}[/bold] cases, zero Docker)\n"
            f"Candidate: [bold]{agent.name}@{agent.scaffold_version}[/bold] | "
            f"Model: [bold]{model_cfg.name}[/bold] | concurrency={concurrency}",
            title="tb-eval single-step run",
        )
    )

    report = run_single_step_eval(
        cases,
        agent,
        model_name=model_cfg.name,
        dataset_path=str(dataset.resolve()),
        concurrency=concurrency,
        replace_system_prompt=not keep_system_prompt,
        strip_reasoning=strip_reasoning,
    )

    table = Table(title="Single-Step Regression Results by Constraint")
    table.add_column("Constraint", style="cyan")
    table.add_column("Passed / Total", justify="right")
    table.add_column("Infra Err", justify="right")
    table.add_column("Pass Rate", justify="right")
    table.add_column("Effective Rate", justify="right")
    for cname, stats in sorted(report.by_constraint.items()):
        table.add_row(
            cname,
            f"{stats['passed']} / {stats['total']}",
            str(stats.get("infra_errors", 0)),
            f"{stats['pass_rate'] * 100:.1f}%",
            f"{stats.get('effective_pass_rate', stats['pass_rate']) * 100:.1f}%",
        )
    table.add_section()
    table.add_row(
        "[bold]OVERALL[/bold]",
        f"[bold]{report.passed_cases} / {report.total_cases}[/bold]",
        f"[bold]{report.infra_error_cases}[/bold]",
        f"[bold]{report.pass_rate * 100:.1f}%[/bold]",
        f"[bold]{report.effective_pass_rate * 100:.1f}%[/bold]",
    )
    console.print(table)
    console.print(
        f"Wall time: [bold]{report.total_wall_time_s:.2f}s[/bold] "
        f"(avg latency {report.avg_latency_ms:.0f}ms) | "
        f"Tokens: {report.total_prompt_tokens:,}P / {report.total_completion_tokens:,}C | "
        f"Est. cost: [bold]${report.total_cost_usd:.4f}[/bold]"
    )

    failed = [r for r in report.results if not r.passed]
    if failed:
        f_table = Table(title=f"Failed Single-Step Cases ({len(failed)})")
        f_table.add_column("Case ID", style="cyan")
        f_table.add_column("Constraint")
        f_table.add_column("Predicted Tool")
        f_table.add_column("Reason")
        for r in failed[:15]:
            f_table.add_row(
                r.case_id,
                r.expected_constraint,
                r.predicted_tool or "-",
                (r.failure_reason or "")[:80],
            )
        console.print(f_table)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
        console.print(f"Saved Single-Step report to [cyan]{output}[/cyan]")


if __name__ == "__main__":
    app()
