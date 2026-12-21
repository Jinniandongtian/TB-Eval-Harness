"""Unit tests for the `tb-eval oracle` CLI subcommand."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

from typer.testing import CliRunner

from tb_eval.cli import app
from tb_eval.schemas import OracleTaskResult, OutcomeRecord

runner = CliRunner()


def _repo_sample_tasks_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "tasks"


def test_cli_oracle_all_pass_writes_report(tmp_path: Path) -> None:
    out_json = tmp_path / "oracle_report.json"

    def fake_run_oracle(self: Any, task: Any, **_kwargs: Any) -> OracleTaskResult:
        return OracleTaskResult(
            task_id=task.task_id,
            format_version=task.format_version,
            passed=True,
            solution_exit_code=0,
            outcome=OutcomeRecord(
                resolved=True,
                verifier_exit_code=0,
                verifier_stdout="PASSED",
                termination_reason="oracle_done",
                reward=1.0,
            ),
            build_time_s=1.0,
            solution_time_s=0.2,
            verify_time_s=0.3,
            total_time_s=1.5,
        )

    with (
        patch("tb_eval.cli.DockerSandboxRunner.client", new_callable=lambda: property(lambda _self: MagicMock())),
        patch("tb_eval.cli.DockerSandboxRunner.run_oracle", new=fake_run_oracle),
    ):
        result = runner.invoke(
            app,
            [
                "oracle",
                "--tasks-dir",
                str(_repo_sample_tasks_dir()),
                "--output",
                str(out_json),
            ],
        )

    assert result.exit_code == 0, result.output
    assert "2/2 passed (100.0%)" in result.output
    assert out_json.is_file()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["total_tasks"] == 2
    assert payload["passed_tasks"] == 2
    assert payload["pass_rate"] == 1.0


def test_cli_oracle_returns_nonzero_when_any_task_fails() -> None:
    def fake_run_oracle(self: Any, task: Any, **_kwargs: Any) -> OracleTaskResult:
        passed = task.task_id == "sample-fix-json"
        return OracleTaskResult(
            task_id=task.task_id,
            format_version=task.format_version,
            passed=passed,
            solution_exit_code=0 if passed else 1,
            outcome=OutcomeRecord(
                resolved=passed,
                verifier_exit_code=0 if passed else 1,
                verifier_stdout="ok" if passed else "AssertionError",
                termination_reason="oracle_done",
                reward=1.0 if passed else 0.0,
            ),
        )

    with (
        patch("tb_eval.cli.DockerSandboxRunner.client", new_callable=lambda: property(lambda _self: MagicMock())),
        patch("tb_eval.cli.DockerSandboxRunner.run_oracle", new=fake_run_oracle),
    ):
        result = runner.invoke(
            app,
            ["oracle", "--tasks-dir", str(_repo_sample_tasks_dir()), "--verbose"],
        )

    assert result.exit_code == 1
    assert "1/2 passed (50.0%)" in result.output
    assert "AssertionError" in result.output


def test_cli_oracle_exits_2_on_missing_tasks_dir(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        ["oracle", "--tasks-dir", str(tmp_path / "does-not-exist")],
    )
    assert result.exit_code == 2
    assert "Task load error" in result.output


def test_cli_run_executes_and_renders_summary_table(tmp_path: Path) -> None:
    from tb_eval.schemas import StepRecord, TrialTrace

    def fake_engine_run(self: Any, **kwargs: Any) -> list[TrialTrace]:
        trace_store = kwargs["trace_store"]
        tasks = kwargs["tasks"]
        on_done = kwargs.get("on_trial_complete")
        traces: list[TrialTrace] = []
        for idx, task in enumerate(tasks, start=1):
            trace = TrialTrace(
                run_id=trace_store.run_id,
                task_id=task.task_id,
                trial_idx=0,
                agent_name="whitebox_bash",
                scaffold_version="v1",
                model_name="deepseek-chat",
                prompt_hash="abc123",
                outcome=OutcomeRecord(
                    resolved=True,
                    verifier_exit_code=0,
                    verifier_stdout="PASSED",
                    termination_reason="agent_finish",
                    reward=1.0,
                ),
                steps=[
                    StepRecord(
                        step_idx=1,
                        tool_name="finish",
                        tool_args={"summary": "done"},
                        observation="ok",
                        exit_code=0,
                    )
                ],
                total_prompt_tokens=120,
                total_completion_tokens=30,
                estimated_cost_usd=0.0002,
                wall_time_s=1.2,
            )
            trace_store.append_trace(trace)
            traces.append(trace)
            if on_done:
                on_done(trace, idx, len(tasks))
        return traces

    with (
        patch(
            "tb_eval.cli.OpenAICompatibleClient.client",
            new_callable=lambda: property(lambda _self: MagicMock()),
        ),
        patch(
            "tb_eval.cli.DockerSandboxRunner.client",
            new_callable=lambda: property(lambda _self: MagicMock()),
        ),
        patch("tb_eval.cli.EvalEngine.run", new=fake_engine_run),
    ):
        result = runner.invoke(
            app,
            [
                "run",
                "--tasks-dir",
                str(_repo_sample_tasks_dir()),
                "--model",
                "deepseek-chat",
                "--scaffold",
                "v1",
                "--trials",
                "1",
                "--max-steps",
                "10",
                "--concurrency",
                "1",
                "--run-id",
                "cli_smoke_01",
                "--runs-dir",
                str(tmp_path / "runs"),
            ],
        )

    assert result.exit_code == 0, result.output
    assert "Resolved 2/2 (100.0%)" in result.output
    assert (tmp_path / "runs" / "cli_smoke_01" / "traces.jsonl").is_file()


def test_cli_run_resume_requires_run_id() -> None:
    result = runner.invoke(
        app,
        [
            "run",
            "--tasks-dir",
            str(_repo_sample_tasks_dir()),
            "--model",
            "deepseek-chat",
            "--resume",
        ],
    )
    assert result.exit_code == 2
    assert "--resume requires an explicit --run-id" in result.output


def test_cli_analyze_calibrate_and_compare_offline_workflow(tmp_path: Path) -> None:
    from tb_eval.harness.trace_store import TraceStore
    from tb_eval.pipeline.calibration import load_calibration_items
    from tb_eval.schemas import StepRecord, TrialTrace

    runs_dir = tmp_path / "runs"

    # Seed two runs: r1 (t1 PASS, t2 FAIL) and r2 (t1 PASS, t2 PASS)
    for rid, t2_ok in (("r1", False), ("r2", True)):
        store = TraceStore(runs_dir=runs_dir, run_id=rid)
        for tid, ok in (("t1", True), ("t2", t2_ok)):
            store.append_trace(
                TrialTrace(
                    run_id=rid,
                    task_id=tid,
                    trial_idx=0,
                    agent_name="whitebox_bash",
                    scaffold_version="v1",
                    model_name="mock",
                    prompt_hash="abc",
                    instruction=f"Task {tid}",
                    outcome=OutcomeRecord(
                        resolved=ok,
                        verifier_exit_code=0 if ok else 1,
                        verifier_stdout="PASSED" if ok else "AssertionError",
                        termination_reason="agent_finish",
                    ),
                    steps=[
                        StepRecord(
                            step_idx=1,
                            tool_name="execute_bash",
                            tool_args={"command": "ls /app && sed -i 's/a/b/' /app/f"},
                            observation="Exit code: 0\nok",
                            exit_code=0,
                        ),
                        StepRecord(
                            step_idx=2,
                            tool_name="finish",
                            tool_args={"summary": "done"},
                            observation="ack",
                            exit_code=0,
                        ),
                    ],
                    estimated_cost_usd=0.01,
                    wall_time_s=2.0,
                )
            )

    # 1. `tb-eval analyze --skip-llm`
    for rid in ("r1", "r2"):
        res_an = runner.invoke(
            app,
            ["analyze", "--run-id", rid, "--runs-dir", str(runs_dir), "--skip-llm"],
        )
        assert res_an.exit_code == 0, res_an.output
        assert (runs_dir / rid / "parsed_metrics.jsonl").is_file()
        assert (runs_dir / rid / "attributions.jsonl").is_file()
        assert (runs_dir / rid / "summary.json").is_file()
        assert (runs_dir / rid / "report.md").is_file()

    # 2. `tb-eval calibrate export --blind` & `tb-eval calibrate score`
    cal_file = tmp_path / "cal.jsonl"
    res_exp = runner.invoke(
        app,
        [
            "calibrate",
            "export",
            "--run-id",
            "r1",
            "--runs-dir",
            str(runs_dir),
            "--output",
            str(cal_file),
            "--blind",
        ],
    )
    assert res_exp.exit_code == 0, res_exp.output
    items = load_calibration_items(cal_file)
    assert len(items) == 1 and items[0].blinded is True
    # Annotate the single failed item matching offline heuristic (premature_termination)
    annotated = items[0].model_copy(update={"human_category": "premature_termination"})
    cal_file.write_text(annotated.model_dump_json() + "\n", encoding="utf-8")

    res_score = runner.invoke(
        app,
        ["calibrate", "score", "--input", str(cal_file), "--runs-dir", str(runs_dir)],
    )
    assert res_score.exit_code == 0, res_score.output
    assert "100.00%" in res_score.output
    assert "Avg Judge Cost / Trace" in res_score.output
    assert "Avg Binary Search Rounds" in res_score.output

    # 2b. `tb-eval analyze --attributions-output` & `tb-eval calibrate score --attributions`
    custom_attr = runs_dir / "r1" / "attributions_alt.jsonl"
    res_an_alt = runner.invoke(
        app,
        [
            "analyze",
            "--run-id",
            "r1",
            "--runs-dir",
            str(runs_dir),
            "--skip-llm",
            "--attributions-output",
            str(custom_attr),
        ],
    )
    assert res_an_alt.exit_code == 0, res_an_alt.output
    assert custom_attr.is_file()

    res_score_alt = runner.invoke(
        app,
        [
            "calibrate",
            "score",
            "--input",
            str(cal_file),
            "--attributions",
            str(custom_attr),
        ],
    )
    assert res_score_alt.exit_code == 0, res_score_alt.output
    assert "100.00%" in res_score_alt.output

    # 3. `tb-eval compare --run-id r1 --run-id r2`
    cmp_md = tmp_path / "compare.md"
    res_cmp = runner.invoke(
        app,
        [
            "compare",
            "--run-id",
            "r1",
            "--run-id",
            "r2",
            "--runs-dir",
            str(runs_dir),
            "--output",
            str(cmp_md),
        ],
    )
    assert res_cmp.exit_code == 0, res_cmp.output
    assert "t2" in res_cmp.output
    assert cmp_md.is_file()


def test_cli_oracle_supports_tasks_file(tmp_path: Path) -> None:
    tasks_file = tmp_path / "bench.txt"
    tasks_file.write_text("# Sample benchmark list\nsample-fix-json  # inline comment\n", encoding="utf-8")

    def fake_run_oracle(self: Any, task: Any, **_kwargs: Any) -> OracleTaskResult:
        return OracleTaskResult(
            task_id=task.task_id,
            format_version=task.format_version,
            passed=True,
            solution_exit_code=0,
            outcome=OutcomeRecord(
                resolved=True,
                verifier_exit_code=0,
                verifier_stdout="PASSED",
                termination_reason="oracle_done",
                reward=1.0,
            ),
        )

    with (
        patch("tb_eval.cli.DockerSandboxRunner.client", new_callable=lambda: property(lambda _self: MagicMock())),
        patch("tb_eval.cli.DockerSandboxRunner.run_oracle", new=fake_run_oracle),
    ):
        result = runner.invoke(
            app,
            [
                "oracle",
                "--tasks-dir",
                str(_repo_sample_tasks_dir()),
                "--tasks-file",
                str(tasks_file),
            ],
        )

    assert result.exit_code == 0, result.output
    assert "1/1 passed (100.0%)" in result.output


def test_cli_single_step_export_and_run(tmp_path: Path) -> None:
    from tb_eval.agents.whitebox_bash import NO_TOOL_CALL_SENTINEL
    from tb_eval.harness.trace_store import TraceStore
    from tb_eval.schemas import LLMResponse, StepRecord, ToolCallPayload, TrialTrace

    runs_dir = tmp_path / "runs"
    store = TraceStore(runs_dir=runs_dir, run_id="r_ss_cli")
    store.append_trace(
        TrialTrace(
            run_id="r_ss_cli",
            task_id="demo-task",
            trial_idx=0,
            agent_name="whitebox_bash",
            scaffold_version="v1",
            model_name="mock",
            prompt_hash="h",
            instruction="Do task",
            outcome=OutcomeRecord(
                resolved=True,
                verifier_exit_code=0,
                verifier_stdout="ok",
                termination_reason="agent_finish",
            ),
            steps=[
                StepRecord(
                    step_idx=1,
                    tool_name=NO_TOOL_CALL_SENTINEL,
                    tool_args={},
                    observation="Error: no tool",
                    parse_error="Model returned a response without calling any tool.",
                )
            ],
            messages=[
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "Do task"},
                {"role": "assistant", "content": "done"},
                {"role": "user", "content": "Error: no tool"},
            ],
        )
    )

    ss_jsonl = tmp_path / "ss_set.jsonl"
    res_exp = runner.invoke(
        app,
        [
            "single-step",
            "export",
            "--run-id",
            "r_ss_cli",
            "--runs-dir",
            str(runs_dir),
            "--output",
            str(ss_jsonl),
        ],
    )
    assert res_exp.exit_code == 0, res_exp.output
    assert ss_jsonl.is_file()

    out_report = tmp_path / "ss_report.json"

    def fake_chat_completion(self: Any, _messages: Any, **_kwargs: Any) -> LLMResponse:
        return LLMResponse(
            tool_calls=[ToolCallPayload(id="c1", name="finish", arguments_raw='{"summary": "done"}')],
            prompt_tokens=80,
            completion_tokens=15,
            latency_ms=12.0,
            estimated_cost_usd=0.0001,
        )

    with (
        patch(
            "tb_eval.cli.OpenAICompatibleClient.client",
            new_callable=lambda: property(lambda _self: MagicMock()),
        ),
        patch(
            "tb_eval.agents.llm_client.OpenAICompatibleClient.chat_completion",
            new=fake_chat_completion,
        ),
    ):
        res_run = runner.invoke(
            app,
            [
                "single-step",
                "run",
                "--dataset",
                str(ss_jsonl),
                "--model",
                "deepseek-flash",
                "--scaffold",
                "v1",
                "--concurrency",
                "1",
                "--output",
                str(out_report),
            ],
        )

    assert res_run.exit_code == 0, res_run.output
    assert "100.0%" in res_run.output
    assert out_report.is_file()


def test_cli_run_accepts_external_mini_swe_agent(tmp_path: Path) -> None:
    from tb_eval.agents.adapters.mini_swe_agent import MiniSweAgentAdapter
    from tb_eval.schemas import TrialTrace

    captured_agent_types: list[type] = []

    def fake_engine_run(self: Any, **kwargs: Any) -> list[TrialTrace]:
        captured_agent_types.append(type(kwargs["agent"]))
        return []

    with (
        patch(
            "tb_eval.cli.OpenAICompatibleClient.client",
            new_callable=lambda: property(lambda _self: MagicMock()),
        ),
        patch(
            "tb_eval.cli.DockerSandboxRunner.client",
            new_callable=lambda: property(lambda _self: MagicMock()),
        ),
        patch("tb_eval.cli.EvalEngine.run", new=fake_engine_run),
    ):
        res = runner.invoke(
            app,
            [
                "run",
                "--tasks-dir",
                str(_repo_sample_tasks_dir()),
                "--model",
                "deepseek-flash",
                "--agent",
                "mini-swe-agent",
                "--run-id",
                "cli_mini_smoke",
                "--runs-dir",
                str(tmp_path / "runs"),
            ],
        )

    assert res.exit_code == 0, res.output
    assert captured_agent_types == [MiniSweAgentAdapter]


