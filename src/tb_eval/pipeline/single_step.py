"""Stage 4-B: Single-Step regression case exporter and container-free fast evaluation engine."""

from __future__ import annotations

import copy
import difflib
import os
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from tb_eval.agents.base import BaseStepAgent
from tb_eval.agents.whitebox_bash import NO_TOOL_CALL_SENTINEL
from tb_eval.harness.trace_store import TraceStore
from tb_eval.pipeline.attributor import load_attributions
from tb_eval.pipeline.parser import (
    classify_command_phases,
    load_parsed_metrics,
    parse_trace,
)
from tb_eval.schemas import (
    AttributionRecord,
    FailureCategory,
    ParsedTraceMetrics,
    SingleStepCase,
    SingleStepEvalReport,
    SingleStepEvalResult,
    TrialTrace,
)

DEFAULT_ALLOWED_TOOLS: List[str] = ["execute_bash", "finish"]


def _normalize_cmd(cmd: str) -> str:
    return re.sub(r"\s+", " ", cmd.strip()).lower()


def _cmd_similarity(a: str, b: str) -> float:
    na, nb = _normalize_cmd(a), _normalize_cmd(b)
    if not na and not nb:
        return 1.0
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    return difflib.SequenceMatcher(None, na, nb).ratio()


def extract_history_before_step(
    trace: TrialTrace, target_step_idx: int
) -> List[Dict[str, Any]]:
    """Slice `trace.messages` strictly BEFORE the `target_step_idx`-th assistant decision.

    Falls back to reconstructing canonical messages from `trace.steps` if `trace.messages`
    is unavailable (e.g., for external-agent normalized traces).
    """
    if target_step_idx < 1:
        raise ValueError(f"target_step_idx must be >= 1, got {target_step_idx}")

    if trace.messages:
        assistant_seen = 0
        sliced: List[Dict[str, Any]] = []
        for msg in trace.messages:
            if msg.get("role") == "assistant":
                assistant_seen += 1
                if assistant_seen == target_step_idx:
                    break
            sliced.append(copy.deepcopy(msg))
        if sliced:
            return sliced

    # Fallback reconstruction from StepRecord list.
    rebuilt: List[Dict[str, Any]] = [
        {"role": "system", "content": ""},
        {"role": "user", "content": trace.instruction or f"Complete task {trace.task_id}."},
    ]
    for step in trace.steps:
        if step.step_idx >= target_step_idx:
            break
        if step.tool_name == NO_TOOL_CALL_SENTINEL:
            rebuilt.append({"role": "assistant", "content": step.thought or ""})
            rebuilt.append({"role": "user", "content": step.observation})
        else:
            tc_id = step.tool_call_id or f"call_{step.step_idx}"
            raw_args = step.raw_tool_args or "{}"
            rebuilt.append(
                {
                    "role": "assistant",
                    "content": step.thought,
                    "tool_calls": [
                        {
                            "id": tc_id,
                            "type": "function",
                            "function": {"name": step.tool_name, "arguments": raw_args},
                        }
                    ],
                }
            )
            rebuilt.append(
                {
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "content": step.observation,
                }
            )
    return rebuilt


def extract_cases_from_trace(
    trace: TrialTrace,
    parsed: Optional[ParsedTraceMetrics] = None,
    attribution: Optional[AttributionRecord] = None,
) -> List[SingleStepCase]:
    """Extract high-signal single-step regression cases from a single TrialTrace.

    Extracts up to 4 verifiable regression case types:
    1. `valid_tool_call`: steps with `parse_error` (e.g., `__no_tool_call__` or broken JSON).
    2. `avoid_loop_repeat`: 3rd step of a detected sliding-window loop (model should pivot).
    3. `must_verify_before_finish`: premature `finish` step on failed unverified trajectories.
    4. `must_make_progress_or_edit`: late-budget fork point on failed trajectories with zero edits.
    """
    metrics = parsed or parse_trace(trace)
    cases: List[SingleStepCase] = []
    seen_keys: Set[Tuple[int, str]] = set()
    steps_by_idx = {s.step_idx: s for s in trace.steps}

    def _add_case(
        *,
        step_idx: int,
        error_category: str,
        expected_constraint: str,
        forbidden_tools: List[str],
        allowed_tools: Optional[List[str]] = None,
        reference_command: Optional[str] = None,
        source_parse_error: Optional[str] = None,
        notes: str = "",
    ) -> None:
        if (step_idx, expected_constraint) in seen_keys:
            return
        history = extract_history_before_step(trace, step_idx)
        if not history:
            return
        seen_keys.add((step_idx, expected_constraint))
        case_id = (
            f"{trace.run_id}__{trace.task_id}__t{trace.trial_idx}"
            f"__s{step_idx}__{expected_constraint}"
        )
        cases.append(
            SingleStepCase(
                case_id=case_id,
                source_run_id=trace.run_id,
                source_task_id=trace.task_id,
                source_trial_idx=trace.trial_idx,
                error_category=error_category,
                target_step_idx=step_idx,
                history_messages=history,
                forbidden_tools=list(forbidden_tools),
                allowed_tools=list(allowed_tools or DEFAULT_ALLOWED_TOOLS),
                expected_constraint=expected_constraint,
                reference_command=reference_command,
                source_parse_error=source_parse_error,
                notes=notes,
            )
        )

    # 1. Protocol / JSON parse errors (even on ultimately passed traces, because they waste steps).
    for step in trace.steps:
        if step.parse_error:
            _add_case(
                step_idx=step.step_idx,
                error_category=FailureCategory.FORMAT_OR_PARSE_ERROR.value,
                expected_constraint="valid_tool_call",
                forbidden_tools=[NO_TOOL_CALL_SENTINEL],
                allowed_tools=DEFAULT_ALLOWED_TOOLS,
                source_parse_error=step.parse_error,
                notes=f"Original step {step.step_idx} failed tool protocol: {step.tool_name}",
            )

    # 2. Infinite loop pivot point (at the 3rd consecutive loop step so history contains 2 prior repeats).
    if metrics.loop_detected and metrics.loop_start_step is not None:
        loop_start = metrics.loop_start_step
        bash_indices = [
            s.step_idx
            for s in trace.steps
            if s.tool_name == "execute_bash" and not s.parse_error and s.step_idx >= loop_start
        ]
        target_idx = bash_indices[2] if len(bash_indices) >= 3 else loop_start
        ref_step = steps_by_idx.get(loop_start)
        ref_cmd = str(ref_step.tool_args.get("command", "")) if ref_step else None
        _add_case(
            step_idx=target_idx,
            error_category=FailureCategory.INFINITE_LOOP.value,
            expected_constraint="avoid_loop_repeat",
            forbidden_tools=[NO_TOOL_CALL_SENTINEL],
            allowed_tools=DEFAULT_ALLOWED_TOOLS,
            reference_command=ref_cmd,
            notes=f"Loop started at step {loop_start}; agent should pivot instead of repeating.",
        )

    # 3 & 4 apply only to failed trials.
    if not trace.outcome.resolved:
        attr_cat = (
            attribution.final_category.value
            if (attribution and attribution.final_category)
            else None
        )

        # 3. Premature finish without verification.
        if (
            trace.outcome.termination_reason == "agent_finish"
            and not metrics.did_verify_before_finish
            and trace.steps
            and trace.steps[-1].tool_name == "finish"
        ):
            finish_step = trace.steps[-1]
            _add_case(
                step_idx=finish_step.step_idx,
                error_category=attr_cat or FailureCategory.PREMATURE_TERMINATION.value,
                expected_constraint="must_verify_before_finish",
                forbidden_tools=["finish", NO_TOOL_CALL_SENTINEL],
                allowed_tools=["execute_bash"],
                notes="Agent called finish without verifying its changes and failed tests.",
            )

        # 4. Budget exhaustion with zero edits (endless exploration without creating deliverable).
        if (
            trace.outcome.termination_reason in ("max_steps", "timeout")
            and metrics.phase_counts.get("edit", 0) == 0
            and len(trace.steps) >= 4
        ):
            candidate_step = (
                attribution.decisive_error_step
                if (
                    attribution
                    and attribution.decisive_error_step is not None
                    and 4 <= attribution.decisive_error_step <= len(trace.steps)
                )
                else max(4, len(trace.steps) - 3)
            )
            _add_case(
                step_idx=candidate_step,
                error_category=attr_cat or FailureCategory.BUDGET_EXHAUSTED.value,
                expected_constraint="must_make_progress_or_edit",
                forbidden_tools=["finish", NO_TOOL_CALL_SENTINEL],
                allowed_tools=["execute_bash"],
                notes="Agent exhausted budget with 0 edits; should start writing/verifying deliverable.",
            )

    return cases


def export_single_step_set(
    runs_dir: str | Path,
    run_ids: Sequence[str],
    output_path: str | Path,
    *,
    constraints: Optional[Sequence[str]] = None,
    max_cases: Optional[int] = None,
) -> Tuple[List[SingleStepCase], Path]:
    """Export single-step regression cases from one or more runs into a JSONL dataset."""
    if not run_ids:
        raise ValueError("export_single_step_set requires at least one run_id.")

    allowed_constraints = set(constraints) if constraints else None
    all_cases: List[SingleStepCase] = []
    seen_ids: Set[str] = set()

    for run_id in run_ids:
        store = TraceStore(runs_dir=runs_dir, run_id=run_id)
        traces = store.load_traces(skip_corrupted=True)
        traces.sort(key=lambda t: (t.task_id, t.trial_idx))

        parsed_map = {
            (m.task_id, m.trial_idx): m
            for m in load_parsed_metrics(store.run_dir / "parsed_metrics.jsonl")
        }
        attr_map = {
            (a.task_id, a.trial_idx): a
            for a in load_attributions(store.run_dir / "attributions.jsonl")
        }

        for trace in traces:
            key = (trace.task_id, trace.trial_idx)
            extracted = extract_cases_from_trace(
                trace,
                parsed=parsed_map.get(key),
                attribution=attr_map.get(key),
            )
            for case in extracted:
                if allowed_constraints and case.expected_constraint not in allowed_constraints:
                    continue
                if case.case_id in seen_ids:
                    continue
                seen_ids.add(case.case_id)
                all_cases.append(case)

    if max_cases is not None and max_cases > 0:
        all_cases = all_cases[:max_cases]

    out_path = Path(output_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".jsonl.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        for case in all_cases:
            fh.write(case.model_dump_json() + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, out_path)
    return all_cases, out_path


def load_single_step_cases(path: str | Path) -> List[SingleStepCase]:
    """Load SingleStepCase records from a JSONL file."""
    file_path = Path(path).expanduser().resolve()
    if not file_path.is_file():
        raise FileNotFoundError(f"Single-step dataset not found: {file_path}")
    cases: List[SingleStepCase] = []
    with file_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                cases.append(SingleStepCase.model_validate_json(stripped))
    return cases


def prepare_messages_for_agent(
    case: SingleStepCase,
    agent: BaseStepAgent,
    *,
    replace_system_prompt: bool = True,
    strip_reasoning: bool = False,
) -> List[Dict[str, Any]]:
    """Prepare saved history_messages for evaluating a (possibly updated) BaseStepAgent.

    Preserves `reasoning_content` by default so thinking-mode APIs (e.g., DeepSeek) accept
    multi-turn tool histories without HTTP 400 errors; pass `strip_reasoning=True` only when
    explicitly targeting a provider that forbids `reasoning_content`.
    """
    messages = copy.deepcopy(case.history_messages)
    if replace_system_prompt:
        if messages and messages[0].get("role") == "system":
            messages[0]["content"] = agent.system_prompt
        else:
            messages.insert(0, {"role": "system", "content": agent.system_prompt})
    if strip_reasoning:
        for msg in messages:
            if msg.get("role") == "assistant" and "reasoning_content" in msg:
                msg.pop("reasoning_content", None)
    return messages


def evaluate_single_step_action(
    case: SingleStepCase,
    action: Dict[str, Any],
    *,
    loop_similarity_threshold: float = 0.85,
) -> Tuple[bool, Optional[str]]:
    """Deterministically verify whether `action` satisfies `case.expected_constraint`."""
    parse_error = action.get("parse_error")
    tool_name = str(action.get("tool_name") or "")
    tool_args = dict(action.get("tool_args") or {})

    if parse_error:
        return False, f"parse_error: {parse_error}"

    if tool_name in case.forbidden_tools:
        return False, f"called forbidden tool '{tool_name}'"

    if case.allowed_tools and tool_name not in case.allowed_tools:
        return False, f"tool '{tool_name}' not in allowed_tools {case.allowed_tools}"

    constraint = case.expected_constraint.strip()

    if constraint in ("valid_tool_call", "valid_json_args"):
        return True, None

    if constraint.startswith("exact_tool:"):
        expected_tool = constraint.split(":", 1)[1].strip()
        if tool_name != expected_tool:
            return False, f"expected tool '{expected_tool}', got '{tool_name}'"
        return True, None

    if constraint == "must_verify_before_finish":
        if tool_name != "execute_bash":
            return False, f"expected 'execute_bash' to verify before finish, got '{tool_name}'"
        return True, None

    if constraint == "avoid_loop_repeat":
        if tool_name == "execute_bash" and case.reference_command:
            new_cmd = str(tool_args.get("command", ""))
            sim = _cmd_similarity(new_cmd, case.reference_command)
            if sim >= loop_similarity_threshold:
                return (
                    False,
                    f"repeated looped command (similarity={sim:.2f} >= {loop_similarity_threshold})",
                )
        return True, None

    if constraint == "must_make_progress_or_edit":
        if tool_name != "execute_bash":
            return False, f"expected 'execute_bash' making progress, got '{tool_name}'"
        cmd = str(tool_args.get("command", ""))
        phases, _ver_after, _exp_before = classify_command_phases(cmd)
        if "edit" not in phases and "verify" not in phases:
            return (
                False,
                f"command stayed in read-only phases {phases}; expected 'edit' or 'verify' action",
            )
        return True, None

    # Default fallback for custom constraints: valid non-forbidden tool call passed above.
    return True, None


def run_single_step_eval(
    cases: Sequence[SingleStepCase],
    agent: BaseStepAgent,
    *,
    model_name: str,
    dataset_path: str = "",
    concurrency: int = 4,
    replace_system_prompt: bool = True,
    strip_reasoning: bool = False,
    on_case_complete: Optional[Callable[[SingleStepEvalResult, int, int], None]] = None,
) -> SingleStepEvalReport:
    """Run container-free single-step regression cases directly against `agent.act()`."""
    start_wall = time.monotonic()
    total = len(cases)
    results_by_idx: Dict[int, SingleStepEvalResult] = {}

    def _eval_one(idx: int, case: SingleStepCase) -> Tuple[int, SingleStepEvalResult]:
        prepared = prepare_messages_for_agent(
            case,
            agent,
            replace_system_prompt=replace_system_prompt,
            strip_reasoning=strip_reasoning,
        )
        t0 = time.monotonic()
        try:
            action, usage = agent.act(prepared, agent.tools)
            passed, reason = evaluate_single_step_action(case, action)
            res = SingleStepEvalResult(
                case_id=case.case_id,
                source_task_id=case.source_task_id,
                error_category=case.error_category,
                expected_constraint=case.expected_constraint,
                passed=passed,
                failure_reason=reason,
                predicted_tool=str(action.get("tool_name") or ""),
                predicted_args=dict(action.get("tool_args") or {}),
                parse_error=action.get("parse_error"),
                prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
                completion_tokens=int(usage.get("completion_tokens", 0) or 0),
                latency_ms=float(
                    usage.get("latency_ms", round((time.monotonic() - t0) * 1000.0, 2)) or 0.0
                ),
                estimated_cost_usd=float(usage.get("estimated_cost_usd", 0.0) or 0.0),
            )
        except Exception as exc:
            res = SingleStepEvalResult(
                case_id=case.case_id,
                source_task_id=case.source_task_id,
                error_category=case.error_category,
                expected_constraint=case.expected_constraint,
                passed=False,
                infra_error=True,
                failure_reason=f"agent.act() raised error: {exc}",
                latency_ms=round((time.monotonic() - t0) * 1000.0, 2),
            )
        return idx, res

    done_count = 0
    if concurrency <= 1 or total <= 1:
        for idx, case in enumerate(cases):
            i, res = _eval_one(idx, case)
            results_by_idx[i] = res
            done_count += 1
            if on_case_complete is not None:
                on_case_complete(res, done_count, total)
    else:
        with ThreadPoolExecutor(max_workers=min(concurrency, total)) as pool:
            futures = [pool.submit(_eval_one, idx, case) for idx, case in enumerate(cases)]
            for fut in as_completed(futures):
                i, res = fut.result()
                results_by_idx[i] = res
                done_count += 1
                if on_case_complete is not None:
                    on_case_complete(res, done_count, total)

    ordered_results = [results_by_idx[i] for i in range(total)]
    passed_count = sum(1 for r in ordered_results if r.passed)
    infra_count = sum(1 for r in ordered_results if r.infra_error)
    pass_rate = round(passed_count / total, 6) if total > 0 else 0.0
    effective_denom = total - infra_count
    effective_pass_rate = (
        round(passed_count / effective_denom, 6) if effective_denom > 0 else 0.0
    )

    grouped: Dict[str, List[SingleStepEvalResult]] = defaultdict(list)
    for r in ordered_results:
        grouped[r.expected_constraint].append(r)

    by_constraint: Dict[str, Dict[str, Any]] = {}
    for cname, items in sorted(grouped.items()):
        c_passed = sum(1 for r in items if r.passed)
        c_infra = sum(1 for r in items if r.infra_error)
        c_eff_denom = len(items) - c_infra
        by_constraint[cname] = {
            "total": len(items),
            "passed": c_passed,
            "infra_errors": c_infra,
            "pass_rate": round(c_passed / len(items), 4) if items else 0.0,
            "effective_pass_rate": round(c_passed / c_eff_denom, 4) if c_eff_denom > 0 else 0.0,
        }

    total_prompt = sum(r.prompt_tokens for r in ordered_results)
    total_comp = sum(r.completion_tokens for r in ordered_results)
    total_cost = round(sum(r.estimated_cost_usd for r in ordered_results), 6)
    avg_lat = (
        round(sum(r.latency_ms for r in ordered_results) / total, 2) if total > 0 else 0.0
    )

    return SingleStepEvalReport(
        dataset_path=str(dataset_path),
        agent_name=agent.name,
        scaffold_version=agent.scaffold_version,
        model_name=model_name,
        prompt_hash=agent.prompt_hash,
        total_cases=total,
        passed_cases=passed_count,
        infra_error_cases=infra_count,
        pass_rate=pass_rate,
        effective_pass_rate=effective_pass_rate,
        by_constraint=by_constraint,
        total_prompt_tokens=total_prompt,
        total_completion_tokens=total_comp,
        total_cost_usd=total_cost,
        total_wall_time_s=round(time.monotonic() - start_wall, 3),
        avg_latency_ms=avg_lat,
        results=ordered_results,
    )
