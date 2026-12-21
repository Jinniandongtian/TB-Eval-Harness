"""Unit tests for Stage 3 two-level error attributor (`pipeline/attributor.py`)."""

from __future__ import annotations

import json
from typing import Any, Dict, List

import pytest

from tb_eval.pipeline.attributor import (
    TwoLevelAttributor,
    classify_by_rules,
    compute_deterministic_process_checks,
    compute_process_score,
)
from tb_eval.pipeline.parser import parse_trace
from tb_eval.schemas import (
    FailureCategory,
    LLMResponse,
    ModelConfig,
    OutcomeRecord,
    StepRecord,
    TrialTrace,
)


class MockJudgeLLM:
    """Scripted mock OpenAICompatibleClient for attribution tests."""

    def __init__(self, outputs: List[str], *, model_name: str = "mock-judge") -> None:
        self.config = ModelConfig(name=model_name, model_id=model_name)
        self.outputs = list(outputs)
        self.prompts: List[List[Dict[str, Any]]] = []

    def chat_completion(self, messages: List[Dict[str, Any]], **_kwargs: Any) -> LLMResponse:
        self.prompts.append(list(messages))
        content = self.outputs.pop(0)
        return LLMResponse(
            content=content,
            prompt_tokens=200,
            completion_tokens=60,
            latency_ms=25.0,
            estimated_cost_usd=0.001,
        )


def _make_trace(
    steps: List[StepRecord],
    *,
    resolved: bool = False,
    termination_reason: str = "agent_finish",
    verifier_stdout: str = "AssertionError: expected 8080 got 8081",
) -> TrialTrace:
    return TrialTrace(
        run_id="run_attr",
        task_id="task_attr",
        trial_idx=0,
        agent_name="whitebox_bash",
        scaffold_version="v1",
        model_name="deepseek-chat",
        prompt_hash="abc",
        instruction="Fix /app/config.json so port is 8080.",
        outcome=OutcomeRecord(
            resolved=resolved,
            verifier_exit_code=0 if resolved else 1,
            verifier_stdout=verifier_stdout,
            termination_reason=termination_reason,  # type: ignore[arg-type]
        ),
        steps=steps,
    )


def test_level1_rule_screening_priority_and_skip_llm() -> None:
    # 1. infra_error
    t_infra = _make_trace([], termination_reason="infra_error")
    cat, _, _, _ = classify_by_rules(t_infra, parse_trace(t_infra))
    assert cat == FailureCategory.INFRA_ERROR

    # 2. format_or_parse_error (>= 3 parse errors or > 30%)
    t_parse = _make_trace(
        [
            StepRecord(step_idx=1, tool_name="execute_bash", tool_args={}, observation="err", parse_error="bad json"),
            StepRecord(step_idx=2, tool_name="execute_bash", tool_args={}, observation="err", parse_error="bad json"),
            StepRecord(step_idx=3, tool_name="finish", tool_args={"summary": "done"}, observation="ack", exit_code=0),
        ]
    )
    cat2, step2, _, _ = classify_by_rules(t_parse, parse_trace(t_parse))
    assert cat2 == FailureCategory.FORMAT_OR_PARSE_ERROR
    assert step2 == 1

    # 3. infinite_loop
    t_loop = _make_trace(
        [
            StepRecord(step_idx=1, tool_name="execute_bash", tool_args={"command": "python3 app.py"}, observation="Exit code: 1\nerr", exit_code=1),
            StepRecord(step_idx=2, tool_name="execute_bash", tool_args={"command": "python3 app.py"}, observation="Exit code: 1\nerr", exit_code=1),
            StepRecord(step_idx=3, tool_name="execute_bash", tool_args={"command": "python3 app.py"}, observation="Exit code: 1\nerr", exit_code=1),
        ],
        termination_reason="max_steps",
    )
    cat3, step3, _, _ = classify_by_rules(t_loop, parse_trace(t_loop))
    assert cat3 == FailureCategory.INFINITE_LOOP
    assert step3 == 1

    # 4. budget_exhausted (max_steps without loop)
    t_budget = _make_trace(
        [
            StepRecord(step_idx=1, tool_name="execute_bash", tool_args={"command": "ls /app"}, observation="Exit code: 0\nfiles", exit_code=0),
            StepRecord(step_idx=2, tool_name="execute_bash", tool_args={"command": "cat /app/a.py"}, observation="Exit code: 0\ncode", exit_code=0),
        ],
        termination_reason="max_steps",
    )
    cat4, _, _, _ = classify_by_rules(t_budget, parse_trace(t_budget))
    assert cat4 == FailureCategory.BUDGET_EXHAUSTED

    # 5. Logical failure in --skip-llm mode falls back to premature_termination if unverified
    t_logic = _make_trace(
        [
            StepRecord(step_idx=1, tool_name="execute_bash", tool_args={"command": "cat /app/config.json"}, observation="Exit code: 0\n{}", exit_code=0),
            StepRecord(step_idx=2, tool_name="execute_bash", tool_args={"command": "sed -i 's/1/2/' /app/config.json"}, observation="Exit code: 0\n", exit_code=0),
            StepRecord(step_idx=3, tool_name="finish", tool_args={"summary": "done"}, observation="ack", exit_code=0),
        ]
    )
    offline_attr = TwoLevelAttributor(skip_llm=True).attribute(t_logic)
    assert offline_attr.attribution_level == "rule"
    assert offline_attr.rule_category is None
    assert offline_attr.final_category == FailureCategory.PREMATURE_TERMINATION
    assert offline_attr.process_checks["verified_before_finish"] is False
    assert offline_attr.process_score == compute_process_score(offline_attr.process_checks)


def test_level2_all_at_once_with_json_retry_and_boolean_rubric() -> None:
    t_logic = _make_trace(
        [
            StepRecord(step_idx=1, tool_name="execute_bash", tool_args={"command": "cat /app/config.json"}, observation="Exit code: 0\n{}", exit_code=0),
            StepRecord(step_idx=2, tool_name="execute_bash", tool_args={"command": "cat > /app/config.json <<'EOF'\n{\"port\": 8081}\nEOF"}, observation="Exit code: 0\n", exit_code=0),
            StepRecord(step_idx=3, tool_name="execute_bash", tool_args={"command": "python3 -m json.tool /app/config.json"}, observation="Exit code: 0\n", exit_code=0),
            StepRecord(step_idx=4, tool_name="finish", tool_args={"summary": "set port"}, observation="ack", exit_code=0),
        ]
    )
    bad_json = "Here is my analysis: not valid json"
    good_json = json.dumps(
        {
            "final_category": "misunderstood_spec",
            "decisive_error_step": 2,
            "root_cause_summary": "Wrote port 8081 instead of required port 8080.",
            "evidence_quote": "AssertionError: expected 8080 got 8081",
            "process_checks": {
                "inspected_before_edit": True,
                "verified_before_finish": True,
                "no_blind_retries": True,
                "minimal_redundancy": True,
            },
        }
    )
    mock_llm = MockJudgeLLM([bad_json, good_json])
    attributor = TwoLevelAttributor(llm_client=mock_llm, attribution_mode="all_at_once")  # type: ignore[arg-type]

    rec = attributor.attribute(t_logic)
    assert rec.attribution_level == "llm"
    assert rec.attribution_mode == "all_at_once"
    assert rec.final_category == FailureCategory.MISUNDERSTOOD_SPEC
    assert rec.decisive_error_step == 2
    assert rec.process_score == 1.0
    assert rec.judge_model == "mock-judge"
    # Two LLM calls (1 retry) summed accurately
    assert rec.judge_prompt_tokens == 400
    assert rec.judge_completion_tokens == 120
    assert rec.judge_cost_usd == pytest.approx(0.002)
    assert rec.judge_latency_ms == pytest.approx(50.0)


def test_level2_binary_search_converges_on_long_trajectory() -> None:
    # 12-step non-looping trajectory (> 6 steps triggers binary search): decisive bug is at step 9.
    distinct_cmds = [
        "ls -la /app",
        "cat /app/README.md",
        "git status && git log -n 5",
        "find /app/src -name '*.py'",
        "grep -rn 'port' /app/src",
        "cat /app/src/server.py",
        "python3 -c 'import sys; print(sys.version)'",
        "cat /app/config.yaml",
        "sed -i 's/8080/9090/' /app/config.yaml",
        "python3 -m py_compile /app/src/server.py",
        "cat /app/config.yaml",
    ]
    steps = [
        StepRecord(
            step_idx=i,
            tool_name="execute_bash",
            tool_args={"command": cmd},
            observation=f"Exit code: 0\noutput for step {i}",
            exit_code=0,
        )
        for i, cmd in enumerate(distinct_cmds, start=1)
    ] + [
        StepRecord(step_idx=12, tool_name="finish", tool_args={"summary": "done"}, observation="ack", exit_code=0)
    ]
    t_long = _make_trace(steps)

    # Trace indices: [1..12]
    # Round 1: mid=6 -> [1..6] vs [7..12] -> "second" => [7..12]
    # Round 2: mid=9 -> [7..9] vs [10..12] -> "first"  => [7..9]
    # Round 3: mid=8 -> [7..8] vs [9..9]   -> "second" => [9..9] (hi - lo == 0, stops!)
    mock_llm = MockJudgeLLM(
        [
            json.dumps({"half": "second", "reason": "Bug happened in later edits"}),
            json.dumps({"half": "first", "reason": "Wrong edit happened before step 10"}),
            json.dumps({"half": "second", "reason": "Step 9 wrote wrong value"}),
            json.dumps(
                {
                    "final_category": "wrong_diagnosis",
                    "decisive_error_step": 9,
                    "root_cause_summary": "Step 9 misdiagnosed the failing module.",
                    "evidence_quote": "echo step_9",
                    "process_checks": {
                        "inspected_before_edit": True,
                        "verified_before_finish": False,
                        "no_blind_retries": True,
                        "minimal_redundancy": False,
                    },
                }
            ),
        ]
    )

    attributor = TwoLevelAttributor(llm_client=mock_llm, attribution_mode="binary_search")  # type: ignore[arg-type]
    rec = attributor.attribute(t_long)

    assert rec.attribution_level == "llm"
    assert rec.attribution_mode == "binary_search"
    assert rec.binary_search_rounds == 3
    assert rec.decisive_error_step == 9
    assert rec.final_category == FailureCategory.WRONG_DIAGNOSIS
    assert rec.process_score == pytest.approx(0.5)
    # 3 bisection calls + 1 final classification call = 4 calls
    assert len(mock_llm.prompts) == 4
    assert rec.judge_cost_usd == pytest.approx(0.004)
    assert rec.judge_latency_ms == pytest.approx(100.0)
    # Verify narrowed focus window [9, 9] was passed into final classification prompt
    assert "[9, 9]" in mock_llm.prompts[-1][1]["content"]


def test_passed_trace_and_llm_on_all_failures_flag() -> None:
    t_pass = _make_trace(
        [
            StepRecord(step_idx=1, tool_name="execute_bash", tool_args={"command": "ls /app"}, observation="Exit code: 0\n", exit_code=0),
            StepRecord(step_idx=2, tool_name="execute_bash", tool_args={"command": "sed -i 's/a/b/' /app/x"}, observation="Exit code: 0\n", exit_code=0),
            StepRecord(step_idx=3, tool_name="execute_bash", tool_args={"command": "pytest"}, observation="Exit code: 0\n", exit_code=0),
            StepRecord(step_idx=4, tool_name="finish", tool_args={"summary": "ok"}, observation="ack", exit_code=0),
        ],
        resolved=True,
    )
    passed_rec = TwoLevelAttributor(skip_llm=True).attribute(t_pass)
    assert passed_rec.attribution_level == "passed"
    assert passed_rec.final_category is None
    assert passed_rec.process_score == 1.0
    assert compute_deterministic_process_checks(t_pass, parse_trace(t_pass)) == passed_rec.process_checks

    # Budget failure normally stays at Level 1 unless llm_on_all_failures=True
    t_budget = _make_trace(
        [StepRecord(step_idx=1, tool_name="execute_bash", tool_args={"command": "ls"}, observation="Exit code: 0\n", exit_code=0)],
        termination_reason="max_steps",
    )
    mock_llm = MockJudgeLLM(
        [
            json.dumps(
                {
                    "final_category": "wrong_diagnosis",
                    "decisive_error_step": 1,
                    "root_cause_summary": "Chased wrong lead until max_steps.",
                    "evidence_quote": "ls",
                    "process_checks": {
                        "inspected_before_edit": True,
                        "verified_before_finish": False,
                        "no_blind_retries": True,
                        "minimal_redundancy": False,
                    },
                }
            )
        ]
    )
    rec_override = TwoLevelAttributor(
        llm_client=mock_llm,  # type: ignore[arg-type]
        llm_on_all_failures=True,
    ).attribute(t_budget)
    assert rec_override.attribution_level == "llm"
    assert rec_override.rule_category == FailureCategory.BUDGET_EXHAUSTED
    assert rec_override.final_category == FailureCategory.WRONG_DIAGNOSIS
