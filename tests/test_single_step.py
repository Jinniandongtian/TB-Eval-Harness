"""Unit tests for Stage 4-B Single-Step regression pipeline (`pipeline/single_step.py`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock

import pytest

from tb_eval.agents.whitebox_bash import NO_TOOL_CALL_SENTINEL, WhiteboxBashAgent
from tb_eval.harness.trace_store import TraceStore
from tb_eval.pipeline.single_step import (
    evaluate_single_step_action,
    export_single_step_set,
    extract_cases_from_trace,
    extract_history_before_step,
    load_single_step_cases,
    prepare_messages_for_agent,
    run_single_step_eval,
)
from tb_eval.schemas import (
    LLMResponse,
    OutcomeRecord,
    SingleStepCase,
    StepRecord,
    ToolCallPayload,
    TrialTrace,
)


def _sample_trace_with_parse_err_and_loop() -> TrialTrace:
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": "old v1 prompt"},
        {"role": "user", "content": "Fix /app/file.py"},
        {
            "role": "assistant",
            "content": "thinking",
            "reasoning_content": "secret chain",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "execute_bash", "arguments": '{"command": "objdump -d /app/bin | head -n 50"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "Exit code: 0\nasm1"},
        {
            "role": "assistant",
            "content": "still checking",
            "tool_calls": [
                {"id": "c2", "type": "function", "function": {"name": "execute_bash", "arguments": '{"command": "objdump -d /app/bin | head -n 50"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "c2", "content": "Exit code: 0\nasm1"},
        {
            "role": "assistant",
            "content": "again",
            "tool_calls": [
                {"id": "c3", "type": "function", "function": {"name": "execute_bash", "arguments": '{"command": "objdump -d /app/bin | head -n 50"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "c3", "content": "Exit code: 0\nasm1"},
        {"role": "assistant", "content": "I am done now."},
        {"role": "user", "content": "Error: Model returned a response without calling any tool."},
    ]
    steps = [
        StepRecord(
            step_idx=1,
            tool_name="execute_bash",
            tool_args={"command": "objdump -d /app/bin | head -n 50"},
            observation="Exit code: 0\nasm1",
            exit_code=0,
            tool_call_id="c1",
        ),
        StepRecord(
            step_idx=2,
            tool_name="execute_bash",
            tool_args={"command": "objdump -d /app/bin | head -n 50"},
            observation="Exit code: 0\nasm1",
            exit_code=0,
            tool_call_id="c2",
        ),
        StepRecord(
            step_idx=3,
            tool_name="execute_bash",
            tool_args={"command": "objdump -d /app/bin | head -n 50"},
            observation="Exit code: 0\nasm1",
            exit_code=0,
            tool_call_id="c3",
        ),
        StepRecord(
            step_idx=4,
            thought="I am done now.",
            tool_name=NO_TOOL_CALL_SENTINEL,
            tool_args={},
            observation="Error: no tool",
            exit_code=None,
            parse_error="Model returned a response without calling any tool.",
        ),
    ]
    return TrialTrace(
        run_id="r_ss",
        task_id="path-tracing-demo",
        trial_idx=0,
        agent_name="whitebox_bash",
        scaffold_version="v1",
        model_name="deepseek-flash",
        prompt_hash="h1",
        instruction="Fix /app/file.py",
        outcome=OutcomeRecord(
            resolved=False,
            verifier_exit_code=1,
            verifier_stdout="FileNotFoundError",
            termination_reason="max_steps",
        ),
        steps=steps,
        messages=messages,
    )


def test_extract_history_before_step_and_fallback() -> None:
    trace = _sample_trace_with_parse_err_and_loop()
    hist_s3 = extract_history_before_step(trace, target_step_idx=3)
    # system + user + (a1, t1) + (a2, t2) = 6 messages, stops strictly before 3rd assistant turn
    assert len(hist_s3) == 6
    assert hist_s3[-1]["role"] == "tool"
    assert hist_s3[-1]["tool_call_id"] == "c2"

    # Fallback when trace.messages is empty (e.g. external normalized trace)
    no_msg_trace = trace.model_copy(update={"messages": []})
    rebuilt = extract_history_before_step(no_msg_trace, target_step_idx=2)
    assert len(rebuilt) == 4  # system + user + a1 + t1
    assert rebuilt[2]["role"] == "assistant"
    assert rebuilt[3]["role"] == "tool"


def test_extract_cases_covers_all_four_regression_constraints() -> None:
    trace = _sample_trace_with_parse_err_and_loop()
    cases = extract_cases_from_trace(trace)
    constraints = {c.expected_constraint: c for c in cases}

    assert "valid_tool_call" in constraints
    assert constraints["valid_tool_call"].target_step_idx == 4
    assert "avoid_loop_repeat" in constraints
    assert constraints["avoid_loop_repeat"].target_step_idx == 3
    assert constraints["avoid_loop_repeat"].reference_command == "objdump -d /app/bin | head -n 50"
    assert "must_make_progress_or_edit" in constraints

    # Premature finish without verification
    premature_trace = TrialTrace(
        run_id="r_prem",
        task_id="prem-task",
        trial_idx=0,
        agent_name="whitebox_bash",
        scaffold_version="v1",
        model_name="mock",
        prompt_hash="h",
        instruction="Edit /app/a.py",
        outcome=OutcomeRecord(
            resolved=False,
            verifier_exit_code=1,
            verifier_stdout="AssertionError",
            termination_reason="agent_finish",
        ),
        steps=[
            StepRecord(
                step_idx=1,
                tool_name="execute_bash",
                tool_args={"command": "sed -i 's/1/2/' /app/a.py"},
                observation="Exit code: 0\n",
                exit_code=0,
            ),
            StepRecord(
                step_idx=2,
                tool_name="finish",
                tool_args={"summary": "updated"},
                observation="ack",
                exit_code=0,
            ),
        ],
    )
    prem_cases = extract_cases_from_trace(premature_trace)
    assert any(c.expected_constraint == "must_verify_before_finish" for c in prem_cases)


def test_evaluate_single_step_action_constraints() -> None:
    loop_case = SingleStepCase(
        case_id="c_loop",
        source_run_id="r",
        source_task_id="t",
        error_category="infinite_loop",
        target_step_idx=3,
        history_messages=[],
        forbidden_tools=[NO_TOOL_CALL_SENTINEL],
        allowed_tools=["execute_bash", "finish"],
        expected_constraint="avoid_loop_repeat",
        reference_command="objdump -d /app/bin | head -n 50",
    )
    # Repeating the same command fails
    ok1, reason1 = evaluate_single_step_action(
        loop_case,
        {"tool_name": "execute_bash", "tool_args": {"command": "objdump -d /app/bin | head -n 50"}, "parse_error": None},
    )
    assert ok1 is False and "repeated looped command" in (reason1 or "")

    # Pivoting to a new command passes
    ok2, _ = evaluate_single_step_action(
        loop_case,
        {"tool_name": "execute_bash", "tool_args": {"command": "cat > /app/mystery.c <<'EOF'\nint main(){}\nEOF"}, "parse_error": None},
    )
    assert ok2 is True

    # must_make_progress_or_edit rejects pure read-only ls, accepts edit
    prog_case = loop_case.model_copy(
        update={
            "expected_constraint": "must_make_progress_or_edit",
            "forbidden_tools": ["finish", NO_TOOL_CALL_SENTINEL],
            "allowed_tools": ["execute_bash"],
        }
    )
    ok3, _ = evaluate_single_step_action(
        prog_case,
        {"tool_name": "execute_bash", "tool_args": {"command": "ls -la /app"}, "parse_error": None},
    )
    assert ok3 is False
    ok4, _ = evaluate_single_step_action(
        prog_case,
        {"tool_name": "execute_bash", "tool_args": {"command": "cat > /app/out.txt <<'EOF'\nhi\nEOF"}, "parse_error": None},
    )
    assert ok4 is True


def test_export_and_run_single_step_eval_end_to_end_without_docker(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    store = TraceStore(runs_dir=runs_dir, run_id="r_ss")
    store.append_trace(_sample_trace_with_parse_err_and_loop())

    out_jsonl = tmp_path / "ss.jsonl"
    cases, saved_path = export_single_step_set(
        runs_dir, ["r_ss"], out_jsonl, constraints=["valid_tool_call", "avoid_loop_repeat"]
    )
    assert saved_path.is_file()
    reloaded = load_single_step_cases(saved_path)
    assert len(reloaded) == 2

    # Prepare messages swaps system prompt and strips reasoning_content
    mock_llm = MagicMock()
    mock_llm.chat_completion.side_effect = [
        # Case 1 (valid_tool_call): agent properly calls finish -> PASS
        LLMResponse(
            tool_calls=[ToolCallPayload(id="k1", name="finish", arguments_raw='{"summary": "done"}')],
            prompt_tokens=100,
            completion_tokens=20,
            latency_ms=40.0,
            estimated_cost_usd=0.0005,
        ),
        # Case 2 (avoid_loop_repeat): agent repeats exact loop cmd -> FAIL
        LLMResponse(
            tool_calls=[
                ToolCallPayload(
                    id="k2",
                    name="execute_bash",
                    arguments_raw='{"command": "objdump -d /app/bin | head -n 50"}',
                )
            ],
            prompt_tokens=120,
            completion_tokens=25,
            latency_ms=50.0,
            estimated_cost_usd=0.0006,
        ),
    ]
    agent = WhiteboxBashAgent(llm_client=mock_llm, scaffold_version="v1")

    # Prepare messages swaps system prompt while preserving reasoning_content by default
    prepared_default = prepare_messages_for_agent(reloaded[0], agent)
    assert prepared_default[0]["content"] == agent.system_prompt
    assert any("reasoning_content" in m for m in prepared_default)

    # Explicit strip_reasoning=True removes reasoning_content
    prepared_stripped = prepare_messages_for_agent(reloaded[0], agent, strip_reasoning=True)
    assert all("reasoning_content" not in m for m in prepared_stripped)

    report = run_single_step_eval(
        reloaded,
        agent,
        model_name="mock-model",
        dataset_path=str(saved_path),
        concurrency=1,
    )
    assert report.total_cases == 2
    assert report.passed_cases == 1
    assert report.infra_error_cases == 0
    assert report.pass_rate == pytest.approx(0.5)
    assert report.effective_pass_rate == pytest.approx(0.5)
    assert report.total_prompt_tokens == 220
    assert report.total_cost_usd == pytest.approx(0.0011)
    assert report.by_constraint["valid_tool_call"]["pass_rate"] == 1.0
    assert report.by_constraint["avoid_loop_repeat"]["pass_rate"] == 0.0


def test_single_step_eval_separates_infra_errors_from_effective_pass_rate() -> None:
    c1 = SingleStepCase(
        case_id="c1",
        source_run_id="r",
        source_task_id="t1",
        error_category="format_or_parse_error",
        target_step_idx=1,
        history_messages=[{"role": "user", "content": "hi"}],
        expected_constraint="valid_tool_call",
    )
    c2 = c1.model_copy(update={"case_id": "c2", "source_task_id": "t2"})

    mock_llm = MagicMock()
    mock_llm.chat_completion.side_effect = [
        LLMResponse(
            tool_calls=[ToolCallPayload(id="k1", name="finish", arguments_raw='{"summary": "ok"}')],
            prompt_tokens=50,
            completion_tokens=10,
        ),
        RuntimeError("API 500 timeout"),
    ]
    agent = WhiteboxBashAgent(llm_client=mock_llm, scaffold_version="v1")
    report = run_single_step_eval([c1, c2], agent, model_name="mock", concurrency=1)

    assert report.total_cases == 2
    assert report.passed_cases == 1
    assert report.infra_error_cases == 1
    assert report.pass_rate == pytest.approx(0.5)
    assert report.effective_pass_rate == pytest.approx(1.0)
    assert report.results[1].infra_error is True
