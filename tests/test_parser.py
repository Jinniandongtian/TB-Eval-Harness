"""Unit tests for Stage 2 deterministic trajectory parser (`pipeline/parser.py`)."""

from __future__ import annotations

from pathlib import Path

from tb_eval.harness.trace_store import TraceStore
from tb_eval.pipeline.parser import (
    classify_command_phases,
    detect_infinite_loop,
    load_parsed_metrics,
    parse_run,
    parse_trace,
)
from tb_eval.schemas import OutcomeRecord, StepRecord, TrialTrace


def _bash(step_idx: int, cmd: str, *, exit_code: int = 0, obs: str = "ok") -> StepRecord:
    return StepRecord(
        step_idx=step_idx,
        tool_name="execute_bash",
        tool_args={"command": cmd},
        observation=f"Exit code: {exit_code}\n{obs}",
        exit_code=exit_code,
    )


def _trace(steps: list[StepRecord], *, resolved: bool = True, term: str = "agent_finish") -> TrialTrace:
    return TrialTrace(
        run_id="r1",
        task_id="t1",
        trial_idx=0,
        agent_name="whitebox_bash",
        scaffold_version="v1",
        model_name="mock",
        prompt_hash="abc",
        outcome=OutcomeRecord(
            resolved=resolved,
            verifier_exit_code=0 if resolved else 1,
            verifier_stdout="ok" if resolved else "FAIL",
            termination_reason=term,  # type: ignore[arg-type]
        ),
        steps=steps,
    )


def test_command_phase_classification_handles_compound_and_benign_redirects() -> None:
    # Benign 2>/dev/null must NOT be misclassified as `edit`
    phases, ver_after, exp_before = classify_command_phases("ls -la /app 2>/dev/null && grep foo /app/a.py")
    assert phases == ["explore"]
    assert ver_after is False

    # Python `-> None:` type hint must NOT trigger shell redirection `>` edit
    phases_py, _, _ = classify_command_phases('python3 -c "def f() -> None: assert True"')
    assert "edit" not in phases_py
    assert "verify" in phases_py

    # Pure `cat > file` write is `edit` (not `explore`)
    phases_write, _, _ = classify_command_phases("cat > /app/config.json <<'EOF'\n{}\nEOF")
    assert phases_write == ["edit"]

    # Compound command: explore + edit + tail verify
    phases_comp, ver_after, exp_before = classify_command_phases(
        "cat /app/config.json && sed -i 's/true/false/' /app/config.json && python3 -c \"import json; json.load(open('/app/config.json'))\""
    )
    assert phases_comp == ["explore", "edit", "verify"]
    assert exp_before is True
    assert ver_after is True


def test_did_verify_before_finish_boundaries() -> None:
    # Case 1: explore -> edit -> verify -> finish => True
    t_verified = _trace(
        [
            _bash(1, "cat /app/config.json"),
            _bash(2, "sed -i 's/a/b/' /app/config.json"),
            _bash(3, "pytest /app/test_local.py"),
            StepRecord(step_idx=4, tool_name="finish", tool_args={"summary": "done"}, observation="ack", exit_code=0),
        ]
    )
    m1 = parse_trace(t_verified)
    assert m1.did_verify_before_finish is True
    assert m1.inspected_before_edit is True
    assert m1.phase_counts["explore"] == 1
    assert m1.phase_counts["edit"] == 1
    assert m1.phase_counts["verify"] == 1
    assert m1.phase_counts["finish"] == 1

    # Case 2: edit AFTER last verify => False (final edit was unverified!)
    t_unverified = _trace(
        [
            _bash(1, "cat /app/app.py"),
            _bash(2, "pytest"),
            _bash(3, "sed -i 's/1/2/' /app/app.py"),
            StepRecord(step_idx=4, tool_name="finish", tool_args={"summary": "done"}, observation="ack", exit_code=0),
        ],
        resolved=False,
    )
    m2 = parse_trace(t_unverified)
    assert m2.did_verify_before_finish is False

    # Case 3: compound tail verify in final edit command => True
    t_tail = _trace(
        [
            _bash(1, "ls /app"),
            _bash(2, "cat > /app/a.json <<'EOF'\n{\"x\": 1}\nEOF\npython3 -m json.tool /app/a.json"),
            StepRecord(step_idx=3, tool_name="finish", tool_args={"summary": "done"}, observation="ack", exit_code=0),
        ]
    )
    assert parse_trace(t_tail).did_verify_before_finish is True

    # Case 4: blind edit without prior explore => inspected_before_edit is False
    t_blind = _trace([_bash(1, "rm /app/file.txt")])
    assert parse_trace(t_blind).inspected_before_edit is False


def test_sliding_window_loop_detection_by_command_and_error() -> None:
    # 3 nearly identical commands => loop detected starting at step 2
    steps_cmd_loop = [
        _bash(1, "ls /app"),
        _bash(2, "python3 /app/run.py --retry 1", exit_code=0),
        _bash(3, "python3 /app/run.py --retry 2", exit_code=0),
        _bash(4, "python3 /app/run.py --retry 3", exit_code=0),
    ]
    looped, start = detect_infinite_loop(steps_cmd_loop)
    assert looped is True
    assert start == 2

    # 3 distinct commands producing the exact same non-zero exit_code & error => loop detected
    steps_err_loop = [
        _bash(1, "gcc main.c", exit_code=1, obs="fatal error: sqlite3.h: No such file or directory"),
        _bash(2, "clang -O2 main.c", exit_code=1, obs="fatal error: sqlite3.h: No such file or directory"),
        _bash(3, "cc -Wall main.c", exit_code=1, obs="fatal error: sqlite3.h: No such file or directory"),
    ]
    looped2, start2 = detect_infinite_loop(steps_err_loop)
    assert looped2 is True
    assert start2 == 1

    # Only 2 repeated commands (< window_size 3) => NOT an infinite loop
    steps_no_loop = [
        _bash(1, "ls /app"),
        _bash(2, "ls /app"),
        _bash(3, "cat /app/config.json"),
    ]
    looped3, start3 = detect_infinite_loop(steps_no_loop)
    assert looped3 is False
    assert start3 is None


def test_parse_run_writes_and_loads_parsed_metrics_jsonl(tmp_path: Path) -> None:
    store = TraceStore(runs_dir=tmp_path, run_id="run_p")
    store.append_trace(
        _trace(
            [
                _bash(1, "ls /app"),
                StepRecord(
                    step_idx=2,
                    tool_name="execute_bash",
                    tool_args={},
                    observation="Error: bad json",
                    exit_code=None,
                    parse_error="Invalid JSON",
                ),
                _bash(3, "cat > /app/out.txt <<'EOF'\nhi\nEOF", exit_code=0),
            ],
            resolved=False,
        )
    )

    metrics, out_path = parse_run(tmp_path, "run_p")
    assert out_path.is_file()
    reloaded = load_parsed_metrics(out_path)
    assert len(reloaded) == 1
    assert reloaded[0] == metrics[0]
    assert reloaded[0].parse_error_count == 1
    assert reloaded[0].first_error_step_heuristic == 2
    assert reloaded[0].redundant_step_count == 1
