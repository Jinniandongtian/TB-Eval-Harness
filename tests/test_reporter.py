"""Unit tests for Stage 4-A reporter (`pass^k`, `pass@k`, summary metrics, multi-run compare)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import pytest

from tb_eval.harness.trace_store import TraceStore, utc_now_iso
from tb_eval.pipeline.attributor import attribute_run
from tb_eval.pipeline.parser import parse_run
from tb_eval.pipeline.reporter import (
    compare_runs,
    compute_pass_at_k,
    compute_pass_pow_k,
    generate_run_report,
)
from tb_eval.schemas import (
    OutcomeRecord,
    RunConfigSnapshot,
    SandboxConfig,
    StepRecord,
    TrialTrace,
)


def test_combinatorial_pass_pow_k_and_pass_at_k_precision() -> None:
    # Single task: 3 successes out of 4 trials
    # pass^1 = 3/4 = 0.75, pass^2 = 3/6 = 0.50, pass^3 = 1/4 = 0.25, pass^4 = 0/1 = 0.0
    # pass@1 = 1 - 1/4 = 0.75, pass@2 = 1 - 0 = 1.0
    single = {"task_a": [True, True, True, False]}
    assert compute_pass_pow_k(single) == {1: 0.75, 2: 0.5, 3: 0.25, 4: 0.0}
    assert compute_pass_at_k(single) == {1: 0.75, 2: 1.0, 3: 1.0, 4: 1.0}

    # Two tasks averaged:
    # task_a: c=4, n=4 => pass^k = 1.0 for k=1..4; pass@k = 1.0
    # task_b: c=2, n=4 => pass^1=0.5, pass^2=1/6, pass^3=0, pass^4=0
    #                  => pass@1=0.5, pass@2=1-1/6=5/6, pass@3=1.0, pass@4=1.0
    two = {
        "task_a": [True, True, True, True],
        "task_b": [True, False, True, False],
    }
    pow_k = compute_pass_pow_k(two)
    at_k = compute_pass_at_k(two)
    assert pow_k[1] == pytest.approx(0.75)
    assert pow_k[2] == pytest.approx((1.0 + 1.0 / 6.0) / 2.0, abs=1e-6)
    assert pow_k[3] == pytest.approx(0.5)
    assert pow_k[4] == pytest.approx(0.5)
    assert at_k[1] == pytest.approx(0.75)
    assert at_k[2] == pytest.approx((1.0 + 5.0 / 6.0) / 2.0, abs=1e-6)
    assert at_k[3] == pytest.approx(1.0)


def _seed_analyzed_run(
    runs_dir: Path,
    run_id: str,
    scaffold_version: str,
    task_specs: List[Tuple[str, int, bool, str, float, int]],
) -> None:
    """Helper to seed a run and run offline parse + attribute + report."""
    store = TraceStore(runs_dir=runs_dir, run_id=run_id)
    store.write_config_snapshot(
        RunConfigSnapshot(
            run_id=run_id,
            created_at=utc_now_iso(),
            agent_name="whitebox_bash",
            scaffold_version=scaffold_version,
            model_name="deepseek-chat",
            model_id="deepseek-chat",
            temperature=0.0,
            system_prompt=f"prompt {scaffold_version}",
            prompt_hash=f"hash_{scaffold_version}",
            max_steps=20,
            num_trials=1,
            concurrency=1,
            tasks_dir="/tmp/tasks",
            task_ids=sorted({t[0] for t in task_specs}),
            sandbox_config=SandboxConfig(),
            git_commit="abcdef123456",
        ),
        overwrite=True,
    )
    distinct_pool = [
        "ls -la /app",
        "cat /app/README.md",
        "git log -n 3 --oneline",
        "grep -rn 'TODO' /app/src",
        "find /app -maxdepth 2 -type f",
        "python3 -c 'import json; print(1)'",
        "sed -i 's/old/new/' /app/main.py",
        "pytest /app/tests/test_core.py",
        "diff -u /app/a.txt /app/b.txt || true",
        "cat /app/main.py",
        "env | sort",
        "wc -l /app/main.py",
    ]
    for task_id, trial_idx, resolved, term, cost, n_steps in task_specs:
        steps = [
            StepRecord(
                step_idx=i,
                tool_name="execute_bash",
                tool_args={"command": distinct_pool[(i - 1) % len(distinct_pool)]},
                observation=f"Exit code: 0\nok_{i}",
                exit_code=0,
            )
            for i in range(1, n_steps + 1)
        ]
        store.append_trace(
            TrialTrace(
                run_id=run_id,
                task_id=task_id,
                trial_idx=trial_idx,
                agent_name="whitebox_bash",
                scaffold_version=scaffold_version,
                model_name="deepseek-chat",
                prompt_hash=f"hash_{scaffold_version}",
                outcome=OutcomeRecord(
                    resolved=resolved,
                    verifier_exit_code=0 if resolved else 1,
                    verifier_stdout="PASSED" if resolved else "FAILED",
                    termination_reason=term,  # type: ignore[arg-type]
                ),
                steps=steps,
                total_prompt_tokens=1000 * n_steps,
                total_completion_tokens=100 * n_steps,
                estimated_cost_usd=cost,
                wall_time_s=float(n_steps * 2),
            )
        )
    parse_run(runs_dir, run_id)
    attribute_run(runs_dir, run_id, skip_llm=True)


def test_generate_run_report_and_effective_rate_with_infra_error(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    _seed_analyzed_run(
        runs_dir,
        "run_v1",
        "v1",
        [
            ("t1", 0, True, "agent_finish", 0.02, 4),
            ("t2", 0, False, "max_steps", 0.06, 10),
            ("t3", 0, False, "infra_error", 0.00, 0),
        ],
    )
    summary, summary_path, report_path = generate_run_report(runs_dir, "run_v1")

    assert summary_path.is_file()
    assert report_path.is_file()
    # Full denominator: 1/3; Effective (excluding 1 infra error): 1/2 = 0.5
    assert summary.resolved_rate == pytest.approx(1 / 3, abs=1e-5)
    assert summary.effective_resolved_rate == pytest.approx(0.5)
    assert summary.infra_error_trials == 1
    assert summary.cost_per_resolved_usd == pytest.approx(0.08)
    assert summary.failure_category_counts["budget_exhausted"] == 1
    assert summary.failure_category_counts["infra_error"] == 1

    md = report_path.read_text(encoding="utf-8")
    assert "# Evaluation Report: `run_v1`" in md
    assert "budget_exhausted" in md
    assert "`t1`" in md


def test_compare_runs_computes_fixes_and_regressions(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    _seed_analyzed_run(
        runs_dir,
        "run_v1",
        "v1",
        [
            ("t1", 0, True, "agent_finish", 0.04, 8),
            ("t2", 0, False, "max_steps", 0.08, 12),
            ("t3", 0, True, "agent_finish", 0.03, 6),
            ("t4", 0, False, "agent_finish", 0.05, 8),
        ],
    )
    _seed_analyzed_run(
        runs_dir,
        "run_v2",
        "v2",
        [
            ("t1", 0, True, "agent_finish", 0.02, 4),   # both pass
            ("t2", 0, True, "agent_finish", 0.03, 6),   # FAIL -> PASS fix
            ("t3", 0, False, "agent_finish", 0.03, 5),  # PASS -> FAIL regression
            ("t4", 0, True, "agent_finish", 0.02, 5),   # FAIL -> PASS fix
        ],
    )

    report, markdown = compare_runs(["run_v1", "run_v2"], runs_dir=runs_dir)
    assert len(report.summaries) == 2
    assert len(report.pairwise_diffs) == 1
    diff = report.pairwise_diffs[0]
    assert diff.common_tasks == 4
    assert diff.improvements == ["t2", "t4"]
    assert diff.regressions == ["t3"]
    assert diff.both_pass == ["t1"]
    assert diff.both_fail == []
    assert diff.delta_resolved_rate == pytest.approx(0.25)
    assert diff.delta_avg_steps == pytest.approx(-3.5)
    assert "FAIL -> PASS" in markdown
    assert "`t2`, `t4`" in markdown
    assert "`t3`" in markdown
