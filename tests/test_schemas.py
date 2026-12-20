"""Unit tests for core Pydantic v2 data contracts in `tb_eval.schemas`."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from tb_eval.schemas import (
    OracleRunReport,
    OracleTaskResult,
    OutcomeRecord,
    SandboxConfig,
    SingleStepCase,
    StepRecord,
    TaskSpec,
    TrialTrace,
)


def test_task_spec_minimal_and_roundtrip() -> None:
    spec = TaskSpec(
        task_id="fix-git",
        task_dir="/tmp/tasks/fix-git",
        instruction="Repair git history.",
        dockerfile_path="/tmp/tasks/fix-git/environment/Dockerfile",
        tests_dir="/tmp/tasks/fix-git/tests",
    )
    assert spec.timeout_sec == 300
    assert spec.solution_script_path is None
    assert spec.format_version == "harbor"

    restored = TaskSpec.model_validate_json(spec.model_dump_json())
    assert restored == spec


def test_trial_trace_nested_roundtrip() -> None:
    step = StepRecord(
        step_idx=1,
        thought="Check repository state",
        tool_name="execute_bash",
        tool_args={"cmd": "git status"},
        observation="On branch main",
        exit_code=0,
        prompt_tokens=120,
        completion_tokens=45,
        latency_ms=312.5,
    )
    outcome = OutcomeRecord(
        resolved=True,
        verifier_exit_code=0,
        verifier_stdout="1 passed",
        termination_reason="agent_finish",
        reward=1.0,
        verifier_details={"reward_source": "reward.txt"},
    )
    trace = TrialTrace(
        run_id="run_20261220_01",
        task_id="fix-git",
        trial_idx=0,
        agent_name="whitebox_bash",
        scaffold_version="react_v1",
        model_name="deepseek-chat",
        prompt_hash="abc123",
        outcome=outcome,
        steps=[step],
        total_prompt_tokens=120,
        total_completion_tokens=45,
        estimated_cost_usd=0.0001,
        wall_time_s=4.2,
    )

    restored = TrialTrace.model_validate_json(trace.model_dump_json())
    assert restored == trace


def test_single_step_case_and_validation() -> None:
    case = SingleStepCase(
        case_id="ss_001",
        source_run_id="run_01",
        source_task_id="fix-git",
        error_category="premature_termination",
        target_step_idx=4,
        history_messages=[{"role": "user", "content": "Fix git history"}],
        forbidden_tools=["finish"],
        expected_constraint="must_verify_before_finish",
    )
    assert case.target_step_idx == 4

    with pytest.raises(ValidationError):
        OutcomeRecord(
            resolved=False,
            verifier_exit_code=1,
            verifier_stdout="",
            termination_reason="invalid_reason",  # type: ignore[arg-type]
        )


def test_sandbox_config_and_oracle_report_validation() -> None:
    cfg = SandboxConfig()
    assert cfg.max_output_chars == 4000

    res = OracleTaskResult(task_id="demo", passed=True)
    report = OracleRunReport(
        tasks_dir="/tmp/tasks",
        total_tasks=1,
        passed_tasks=1,
        failed_tasks=0,
        error_tasks=0,
        pass_rate=1.0,
        results=[res],
    )
    assert report.pass_rate == 1.0
