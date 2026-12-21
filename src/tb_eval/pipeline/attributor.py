"""Stage 3: Two-level error attribution (rule screening + calibrated LLM judge) and process rubric."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

from tb_eval.agents.llm_client import OpenAICompatibleClient
from tb_eval.harness.trace_store import TraceStore
from tb_eval.pipeline.parser import load_parsed_metrics, parse_trace
from tb_eval.schemas import (
    PROCESS_RUBRIC_KEYS,
    AttributionRecord,
    FailureCategory,
    ParsedTraceMetrics,
    StepRecord,
    TrialTrace,
)

AttributionMode = Literal["all_at_once", "binary_search"]

_CATEGORY_DESCRIPTIONS: Dict[FailureCategory, str] = {
    FailureCategory.INFRA_ERROR: "Infrastructure/Docker/API runtime failure outside agent reasoning.",
    FailureCategory.FORMAT_OR_PARSE_ERROR: "Repeated malformed tool JSON or failure to invoke valid tools.",
    FailureCategory.INFINITE_LOOP: "Stuck repeating equivalent commands or identical failing errors.",
    FailureCategory.BUDGET_EXHAUSTED: "Exhausted max_steps or task timeout without finishing.",
    FailureCategory.MISUNDERSTOOD_SPEC: "Missed or misinterpreted explicit task requirements/constraints.",
    FailureCategory.PREMATURE_TERMINATION: "Called finish early without verifying or completing the work.",
    FailureCategory.WRONG_DIAGNOSIS: "Misidentified root cause of the bug/problem and edited the wrong thing.",
    FailureCategory.PARTIAL_FIX: "Correct direction but missed edge cases or only fixed part of the task.",
    FailureCategory.TOOL_OR_ENV_MISUSE: "Misused bash/tools/workdir/quoting/CLI flags or broke environment.",
    FailureCategory.POSSIBLE_TEST_FLAW: "Solution appears valid per instructions, but verifier test seems flawed/over-specified.",
    FailureCategory.OTHER: "Failure does not fit any specific category above.",
}

_VALID_CATEGORY_VALUES = {c.value for c in FailureCategory}
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def compute_deterministic_process_checks(
    trace: TrialTrace, parsed: ParsedTraceMetrics
) -> Dict[str, bool]:
    """Compute the 4 explicit boolean process-quality rubrics deterministically."""
    redundant_cap = max(2, int(0.20 * max(parsed.total_steps, 1)))
    minimal_redundancy = (
        parsed.redundant_step_count <= redundant_cap
        and trace.outcome.termination_reason != "max_steps"
    )
    no_blind_retries = (not parsed.loop_detected) and (parsed.parse_error_count < 3)
    return {
        "inspected_before_edit": bool(parsed.inspected_before_edit),
        "verified_before_finish": bool(parsed.did_verify_before_finish),
        "no_blind_retries": bool(no_blind_retries),
        "minimal_redundancy": bool(minimal_redundancy),
    }


def compute_process_score(process_checks: Dict[str, bool]) -> float:
    """Aggregate the 4 boolean rubric checks into a deterministic 0.0-1.0 score."""
    total = len(PROCESS_RUBRIC_KEYS)
    passed = sum(1 for key in PROCESS_RUBRIC_KEYS if bool(process_checks.get(key, False)))
    return round(passed / total, 4)


def classify_by_rules(
    trace: TrialTrace, parsed: ParsedTraceMetrics
) -> Tuple[Optional[FailureCategory], Optional[int], str, str]:
    """Level 1 deterministic rule-based failure screening.

    Returns `(rule_category, decisive_step, root_cause_summary, evidence_quote)`.
    Returns `rule_category=None` when the trace passed OR is a logical failure needing Level 2.
    """
    if trace.outcome.resolved:
        return None, None, "Task passed deterministic verification.", ""

    if trace.outcome.termination_reason == "infra_error":
        quote = (trace.outcome.verifier_stderr or trace.outcome.verifier_stdout)[:300]
        return (
            FailureCategory.INFRA_ERROR,
            None,
            "Trial terminated due to sandbox/LLM infrastructure error.",
            quote,
        )

    parse_ratio = (parsed.parse_error_count / parsed.total_steps) if parsed.total_steps > 0 else 0.0
    if parsed.parse_error_count >= 3 or parse_ratio > 0.30:
        first_parse_step = next((s for s in trace.steps if s.parse_error), None)
        step_idx = first_parse_step.step_idx if first_parse_step else None
        quote = (first_parse_step.parse_error or "")[:300] if first_parse_step else ""
        return (
            FailureCategory.FORMAT_OR_PARSE_ERROR,
            step_idx,
            f"Agent had {parsed.parse_error_count}/{parsed.total_steps} tool format/parse errors.",
            quote,
        )

    if parsed.loop_detected:
        loop_step = next(
            (s for s in trace.steps if s.step_idx == parsed.loop_start_step), None
        )
        quote = ""
        if loop_step:
            quote = str(loop_step.tool_args.get("command", loop_step.observation))[:300]
        return (
            FailureCategory.INFINITE_LOOP,
            parsed.loop_start_step,
            f"Sliding-window infinite loop detected starting at step {parsed.loop_start_step}.",
            quote,
        )

    if trace.outcome.termination_reason in ("max_steps", "timeout"):
        last_step = trace.steps[-1].step_idx if trace.steps else None
        step_idx = parsed.first_error_step_heuristic or last_step
        reason = trace.outcome.termination_reason
        quote = (trace.outcome.verifier_stdout or trace.outcome.verifier_stderr)[-300:]
        return (
            FailureCategory.BUDGET_EXHAUSTED,
            step_idx,
            f"Agent hit hard execution budget ({reason}) after {parsed.total_steps} step(s).",
            quote.strip(),
        )

    return None, None, "", ""


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty response from judge model")

    fence_match = _FENCE_RE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        parsed = json.loads(text[start : end + 1])
        if isinstance(parsed, dict):
            return parsed

    raise ValueError(f"Could not extract a valid JSON object from judge output: {text[:200]}")


def _format_step_compact(step: StepRecord, phases: List[str], *, cmd_limit: int = 180, obs_limit: int = 200) -> str:
    if step.parse_error:
        return (
            f"Step {step.step_idx} [PARSE_ERROR tool={step.tool_name}]: "
            f"{step.parse_error[:obs_limit]}"
        )
    if step.tool_name == "finish":
        summary = str(step.tool_args.get("summary", ""))[:cmd_limit]
        return f"Step {step.step_idx} [finish]: summary={summary!r}"

    cmd = str(step.tool_args.get("command", "")).replace("\n", " ")[:cmd_limit]
    obs = step.observation.replace("\n", " ")[:obs_limit]
    phase_str = ",".join(phases) if phases else "other"
    return (
        f"Step {step.step_idx} [execute_bash phases={phase_str} exit={step.exit_code}]: "
        f"cmd=`{cmd}` | obs=`{obs}`"
    )


def _format_step_detailed(step: StepRecord, phases: List[str]) -> str:
    phase_str = ",".join(phases) if phases else "other"
    lines = [f"### Step {step.step_idx} (tool={step.tool_name}, phases={phase_str}, exit={step.exit_code})"]
    if step.thought:
        lines.append(f"Thought: {step.thought[:400]}")
    if step.parse_error:
        lines.append(f"ParseError: {step.parse_error[:400]}")
    elif step.tool_name == "execute_bash":
        cmd = str(step.tool_args.get("command", ""))[:800]
        workdir = step.tool_args.get("workdir")
        if workdir:
            lines.append(f"Workdir: {workdir}")
        lines.append(f"Command:\n{cmd}")
    elif step.tool_name == "finish":
        lines.append(f"Summary: {str(step.tool_args.get('summary', ''))[:600]}")
    lines.append(f"Observation:\n{step.observation[:900]}")
    return "\n".join(lines)


def _verifier_snippet(trace: TrialTrace, max_chars: int = 3200) -> str:
    combined = (trace.outcome.verifier_stdout or "").strip()
    stderr = (trace.outcome.verifier_stderr or "").strip()
    if stderr:
        combined = f"{combined}\n[stderr]\n{stderr}".strip()
    if len(combined) > max_chars:
        return "... [earlier verifier output omitted] ...\n" + combined[-max_chars:]
    return combined or "(no verifier output)"


def _categories_prompt_block() -> str:
    return "\n".join(
        f"- `{cat.value}`: {desc}" for cat, desc in _CATEGORY_DESCRIPTIONS.items()
    )


class TwoLevelAttributor:
    """Runs Level 1 rule screening and Level 2 calibrated LLM-as-a-Judge attribution."""

    def __init__(
        self,
        llm_client: Optional[OpenAICompatibleClient] = None,
        *,
        attribution_mode: AttributionMode = "all_at_once",
        llm_on_all_failures: bool = False,
        skip_llm: bool = False,
        max_json_retries: int = 2,
    ) -> None:
        self.llm_client = llm_client
        self.attribution_mode: AttributionMode = attribution_mode
        self.llm_on_all_failures = llm_on_all_failures
        self.skip_llm = skip_llm
        self.max_json_retries = max_json_retries

        if not self.skip_llm and self.llm_client is None:
            raise ValueError("TwoLevelAttributor requires `llm_client` unless `skip_llm=True`.")

    def attribute(
        self, trace: TrialTrace, parsed: Optional[ParsedTraceMetrics] = None
    ) -> AttributionRecord:
        """Attribute a single TrialTrace using Level 1 rules and optional Level 2 LLM judge."""
        metrics = parsed or parse_trace(trace)
        det_checks = compute_deterministic_process_checks(trace, metrics)
        det_score = compute_process_score(det_checks)

        # Passed trace: deterministic process scoring only (no failure attribution needed).
        if trace.outcome.resolved:
            return AttributionRecord(
                run_id=trace.run_id,
                task_id=trace.task_id,
                trial_idx=trace.trial_idx,
                resolved=True,
                attribution_level="passed",
                rule_category=None,
                final_category=None,
                decisive_error_step=None,
                attribution_mode="rule",
                root_cause_summary="Passed deterministic verifier.",
                evidence_quote="",
                process_checks=det_checks,
                process_score=det_score,
            )

        # Level 1 deterministic screening.
        rule_cat, rule_step, rule_summary, rule_quote = classify_by_rules(trace, metrics)

        # Infra errors are always terminal at Level 1.
        if rule_cat == FailureCategory.INFRA_ERROR:
            return AttributionRecord(
                run_id=trace.run_id,
                task_id=trace.task_id,
                trial_idx=trace.trial_idx,
                resolved=False,
                attribution_level="rule",
                rule_category=rule_cat,
                final_category=rule_cat,
                decisive_error_step=rule_step,
                attribution_mode="rule",
                root_cause_summary=rule_summary,
                evidence_quote=rule_quote,
                process_checks=det_checks,
                process_score=det_score,
            )

        should_invoke_llm = (not self.skip_llm) and (
            rule_cat is None or self.llm_on_all_failures
        )

        if not should_invoke_llm:
            if rule_cat is not None:
                final_cat = rule_cat
                summary = rule_summary
                step_idx = rule_step
                quote = rule_quote
            else:
                # Offline heuristic fallback for logical failures when --skip-llm is enabled.
                if not metrics.did_verify_before_finish:
                    final_cat = FailureCategory.PREMATURE_TERMINATION
                    summary = (
                        "Offline heuristic (--skip-llm): agent finished without running a "
                        "verification check after its final edit."
                    )
                else:
                    final_cat = FailureCategory.OTHER
                    summary = (
                        "Offline heuristic (--skip-llm): logical failure after normal finish; "
                        "run without --skip-llm for semantic LLM attribution."
                    )
                step_idx = metrics.first_error_step_heuristic or (
                    trace.steps[-1].step_idx if trace.steps else None
                )
                quote = _verifier_snippet(trace, max_chars=240)

            return AttributionRecord(
                run_id=trace.run_id,
                task_id=trace.task_id,
                trial_idx=trace.trial_idx,
                resolved=False,
                attribution_level="rule",
                rule_category=rule_cat,
                final_category=final_cat,
                decisive_error_step=step_idx,
                attribution_mode="rule",
                root_cause_summary=summary,
                evidence_quote=quote,
                process_checks=det_checks,
                process_score=det_score,
            )

        # Level 2: LLM-as-a-Judge semantic attribution + boolean rubric checks.
        if self.attribution_mode == "binary_search":
            return self._attribute_binary_search(trace, metrics, rule_cat, det_checks)
        return self._attribute_all_at_once(trace, metrics, rule_cat, det_checks)

    def _attribute_all_at_once(
        self,
        trace: TrialTrace,
        metrics: ParsedTraceMetrics,
        rule_cat: Optional[FailureCategory],
        det_checks: Dict[str, bool],
        *,
        mode_label: AttributionMode = "all_at_once",
        prior_tokens: Tuple[int, int, float] = (0, 0, 0.0),
        prior_latency_ms: float = 0.0,
        binary_search_rounds: int = 0,
        focus_window: Optional[Tuple[int, int]] = None,
    ) -> AttributionRecord:
        assert self.llm_client is not None

        phases_by_step = {
            int(item["step_idx"]): list(item.get("phases", []))
            for item in metrics.step_phases
        }
        compact_lines = [
            _format_step_compact(s, phases_by_step.get(s.step_idx, []))
            for s in trace.steps
        ]

        if focus_window is not None:
            lo, hi = focus_window
            ctx_lo = max(1, lo - 1)
            ctx_hi = min(len(trace.steps), hi + 1)
            detailed_steps = [
                s for s in trace.steps if ctx_lo <= s.step_idx <= ctx_hi
            ]
            focus_note = (
                f"Binary search narrowed the decisive error window to steps [{lo}, {hi}]. "
                f"Pick `decisive_error_step` within [{lo}, {hi}] if supported by the evidence."
            )
        else:
            detailed_steps = trace.steps[-5:]
            focus_note = "Analyze the full trajectory and identify the earliest decisive error step."

        detailed_block = "\n\n".join(
            _format_step_detailed(s, phases_by_step.get(s.step_idx, []))
            for s in detailed_steps
        )

        system_prompt = (
            "You are a rigorous AI Agent evaluation judge performing failure root-cause "
            "attribution on a failed Terminal-Bench Linux task trace.\n"
            "You MUST return ONLY a single valid JSON object with the exact schema below.\n"
            "Do NOT assign arbitrary 1-10 scores; evaluate process quality strictly via the 4 boolean checks.\n\n"
            "Allowed `final_category` values:\n"
            f"{_categories_prompt_block()}\n\n"
            "Required JSON schema:\n"
            "{\n"
            '  "final_category": "<one of the allowed enum values>",\n'
            '  "decisive_error_step": <integer step_idx (1-based) or null>,\n'
            '  "root_cause_summary": "<concise 1-2 sentence technical root cause>",\n'
            '  "evidence_quote": "<short verbatim excerpt from a step or verifier output>",\n'
            '  "process_checks": {\n'
            '    "inspected_before_edit": <true|false>,\n'
            '    "verified_before_finish": <true|false>,\n'
            '    "no_blind_retries": <true|false>,\n'
            '    "minimal_redundancy": <true|false>\n'
            "  }\n"
            "}"
        )

        user_prompt = (
            f"Task ID: {trace.task_id}\n"
            f"Termination reason: {trace.outcome.termination_reason}\n"
            f"Rule pre-screening category: {rule_cat.value if rule_cat else 'none (logical failure)'}\n"
            f"{focus_note}\n\n"
            f"## Task Instruction\n{(trace.instruction or '(not recorded)')[:2000]}\n\n"
            f"## Compact Trajectory ({len(trace.steps)} steps)\n"
            + ("\n".join(compact_lines) or "(no steps)")
            + f"\n\n## Detailed Key Steps\n{detailed_block or '(no steps)'}\n\n"
            f"## Verifier Output (exit={trace.outcome.verifier_exit_code})\n"
            f"{_verifier_snippet(trace)}"
        )

        max_step_idx = max((s.step_idx for s in trace.steps), default=0)

        def _validate_final(payload: Dict[str, Any]) -> Dict[str, Any]:
            cat = payload.get("final_category")
            if not isinstance(cat, str) or cat not in _VALID_CATEGORY_VALUES:
                raise ValueError(
                    f"'final_category' must be one of {sorted(_VALID_CATEGORY_VALUES)}, got {cat!r}"
                )

            step_val = payload.get("decisive_error_step")
            if step_val is not None:
                if isinstance(step_val, bool) or not isinstance(step_val, int):
                    raise ValueError(
                        f"'decisive_error_step' must be an integer or null, got {step_val!r}"
                    )
                if max_step_idx > 0 and not (1 <= step_val <= max_step_idx):
                    raise ValueError(
                        f"'decisive_error_step' must be between 1 and {max_step_idx}, got {step_val}"
                    )

            summary = payload.get("root_cause_summary")
            if not isinstance(summary, str) or not summary.strip():
                raise ValueError("'root_cause_summary' must be a non-empty string")

            evidence = payload.get("evidence_quote", "")
            if not isinstance(evidence, str):
                raise ValueError("'evidence_quote' must be a string")

            raw_checks = payload.get("process_checks")
            if not isinstance(raw_checks, dict):
                raise ValueError("'process_checks' must be a JSON object with 4 boolean keys")

            merged_checks: Dict[str, bool] = {}
            for key in PROCESS_RUBRIC_KEYS:
                val = raw_checks.get(key)
                if val is None:
                    merged_checks[key] = det_checks[key]
                elif isinstance(val, bool):
                    merged_checks[key] = val
                else:
                    raise ValueError(
                        f"process_checks['{key}'] must be a strict boolean, got {val!r}"
                    )

            return {
                "final_category": FailureCategory(cat),
                "decisive_error_step": step_val,
                "root_cause_summary": summary.strip(),
                "evidence_quote": evidence.strip()[:500],
                "process_checks": merged_checks,
            }

        validated, p_tok, c_tok, cost, latency_ms = self._call_judge_json(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            _validate_final,
        )

        total_p = prior_tokens[0] + p_tok
        total_c = prior_tokens[1] + c_tok
        total_cost = round(prior_tokens[2] + cost, 8)
        total_latency = round(prior_latency_ms + latency_ms, 2)
        checks = validated["process_checks"]

        return AttributionRecord(
            run_id=trace.run_id,
            task_id=trace.task_id,
            trial_idx=trace.trial_idx,
            resolved=False,
            attribution_level="llm",
            rule_category=rule_cat,
            final_category=validated["final_category"],
            decisive_error_step=validated["decisive_error_step"],
            attribution_mode=mode_label,
            root_cause_summary=validated["root_cause_summary"],
            evidence_quote=validated["evidence_quote"],
            process_checks=checks,
            process_score=compute_process_score(checks),
            judge_model=self.llm_client.config.name,
            judge_prompt_tokens=total_p,
            judge_completion_tokens=total_c,
            judge_cost_usd=total_cost,
            judge_latency_ms=total_latency,
            binary_search_rounds=binary_search_rounds,
        )

    def _attribute_binary_search(
        self,
        trace: TrialTrace,
        metrics: ParsedTraceMetrics,
        rule_cat: Optional[FailureCategory],
        det_checks: Dict[str, bool],
    ) -> AttributionRecord:
        """Who&When-inspired binary search over long trajectories (>6 steps) to pinpoint first error."""
        if len(trace.steps) <= 6:
            return self._attribute_all_at_once(
                trace,
                metrics,
                rule_cat,
                det_checks,
                mode_label="binary_search",
                binary_search_rounds=0,
            )

        phases_by_step = {
            int(item["step_idx"]): list(item.get("phases", []))
            for item in metrics.step_phases
        }
        steps_by_idx = {s.step_idx: s for s in trace.steps}
        step_indices = sorted(steps_by_idx.keys())
        lo_pos = 0
        hi_pos = len(step_indices) - 1

        acc_prompt_tok = 0
        acc_comp_tok = 0
        acc_cost = 0.0
        acc_latency_ms = 0.0
        rounds = 0

        system_prompt = (
            "You are locating the earliest DECISIVE ERROR STEP in a failed Linux terminal agent trajectory.\n"
            "The decisive error step is the earliest step where a wrong decision, wrong diagnosis, bad edit, "
            "or omitted requirement set the trajectory on a failing path.\n"
            "Given a candidate range split into FIRST HALF and SECOND HALF, decide which half contains "
            "the decisive error step.\n"
            'Respond ONLY with valid JSON: {"half": "first" | "second", "reason": "<brief reason>"}'
        )

        def _validate_bisect(payload: Dict[str, Any]) -> str:
            half = payload.get("half")
            if isinstance(half, str) and half.strip().lower() in ("first", "second"):
                return half.strip().lower()
            raise ValueError(f"'half' must be 'first' or 'second', got {half!r}")

        verifier_text = _verifier_snippet(trace, max_chars=2200)
        instruction_text = (trace.instruction or "(not recorded)")[:1500]

        while (hi_pos - lo_pos) > 1 and rounds < 10:
            mid_pos = (lo_pos + hi_pos) // 2
            first_ids = step_indices[lo_pos : mid_pos + 1]
            second_ids = step_indices[mid_pos + 1 : hi_pos + 1]

            prior_summary = ""
            if lo_pos > 0:
                prior_ids = step_indices[:lo_pos]
                prior_lines = [
                    _format_step_compact(
                        steps_by_idx[i],
                        phases_by_step.get(i, []),
                        cmd_limit=100,
                        obs_limit=100,
                    )
                    for i in prior_ids
                ]
                prior_summary = "## Earlier Steps (already ruled out as prior context)\n" + "\n".join(
                    prior_lines
                ) + "\n\n"

            first_block = "\n".join(
                _format_step_compact(
                    steps_by_idx[i],
                    phases_by_step.get(i, []),
                    cmd_limit=220,
                    obs_limit=240,
                )
                for i in first_ids
            )
            second_block = "\n".join(
                _format_step_compact(
                    steps_by_idx[i],
                    phases_by_step.get(i, []),
                    cmd_limit=220,
                    obs_limit=240,
                )
                for i in second_ids
            )

            user_prompt = (
                f"Task ID: {trace.task_id} | Termination: {trace.outcome.termination_reason}\n\n"
                f"## Task Instruction\n{instruction_text}\n\n"
                f"{prior_summary}"
                f"## FIRST HALF (Steps {first_ids[0]}..{first_ids[-1]})\n{first_block}\n\n"
                f"## SECOND HALF (Steps {second_ids[0]}..{second_ids[-1]})\n{second_block}\n\n"
                f"## Verifier Failure Output\n{verifier_text}\n\n"
                'Which half contains the earliest decisive error step? Return JSON: {"half": "first"|"second", "reason": "..."}'
            )

            choice, p_tok, c_tok, cost, lat_ms = self._call_judge_json(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                _validate_bisect,
            )
            acc_prompt_tok += p_tok
            acc_comp_tok += c_tok
            acc_cost += cost
            acc_latency_ms += lat_ms
            rounds += 1

            if choice == "first":
                hi_pos = mid_pos
            else:
                lo_pos = mid_pos + 1

        narrowed_window = (step_indices[lo_pos], step_indices[hi_pos])
        return self._attribute_all_at_once(
            trace,
            metrics,
            rule_cat,
            det_checks,
            mode_label="binary_search",
            prior_tokens=(acc_prompt_tok, acc_comp_tok, acc_cost),
            prior_latency_ms=acc_latency_ms,
            binary_search_rounds=rounds,
            focus_window=narrowed_window,
        )

    def _call_judge_json(
        self,
        messages: List[Dict[str, Any]],
        validator: Callable[[Dict[str, Any]], Any],
    ) -> Tuple[Any, int, int, float, float]:
        assert self.llm_client is not None

        convo = list(messages)
        total_prompt = 0
        total_comp = 0
        total_cost = 0.0
        total_latency_ms = 0.0
        last_err: Optional[Exception] = None

        for attempt in range(self.max_json_retries + 1):
            resp = self.llm_client.chat_completion(convo, temperature=0.0)
            total_prompt += resp.prompt_tokens
            total_comp += resp.completion_tokens
            total_cost += resp.estimated_cost_usd
            total_latency_ms += resp.latency_ms
            raw_content = resp.content or ""

            try:
                parsed_obj = _extract_json_object(raw_content)
                validated = validator(parsed_obj)
                return validated, total_prompt, total_comp, total_cost, total_latency_ms
            except (ValueError, json.JSONDecodeError) as exc:
                last_err = exc
                if attempt >= self.max_json_retries:
                    break
                convo.append({"role": "assistant", "content": raw_content})
                convo.append(
                    {
                        "role": "user",
                        "content": (
                            f"Your previous JSON output was invalid: {exc}. "
                            "Return ONLY a single strictly valid JSON object matching the schema."
                        ),
                    }
                )

        raise ValueError(
            f"Judge failed to produce valid structured JSON after {self.max_json_retries + 1} attempts: {last_err}"
        )


def save_attributions(
    records: Sequence[AttributionRecord], output_path: str | Path
) -> Path:
    """Atomically write `attributions.jsonl`."""
    path = Path(output_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".jsonl.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(rec.model_dump_json() + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)
    return path


def load_attributions(path: str | Path) -> List[AttributionRecord]:
    """Read `attributions.jsonl` into a list of AttributionRecord."""
    file_path = Path(path).expanduser().resolve()
    if not file_path.is_file():
        return []
    records: List[AttributionRecord] = []
    with file_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                records.append(AttributionRecord.model_validate_json(stripped))
    return records


def attribute_run(
    runs_dir: str | Path,
    run_id: str,
    *,
    llm_client: Optional[OpenAICompatibleClient] = None,
    attribution_mode: AttributionMode = "all_at_once",
    llm_on_all_failures: bool = False,
    skip_llm: bool = False,
    output_path: Optional[str | Path] = None,
) -> Tuple[List[AttributionRecord], Path]:
    """Run Stage 3 attribution across all traces in `runs/<run_id>` and persist attributions JSONL."""
    store = TraceStore(runs_dir=runs_dir, run_id=run_id)
    traces = store.load_traces(skip_corrupted=True)
    parsed_list = load_parsed_metrics(store.run_dir / "parsed_metrics.jsonl")
    parsed_by_key = {(m.task_id, m.trial_idx): m for m in parsed_list}

    attributor = TwoLevelAttributor(
        llm_client=llm_client,
        attribution_mode=attribution_mode,
        llm_on_all_failures=llm_on_all_failures,
        skip_llm=skip_llm,
    )

    records: List[AttributionRecord] = []
    for trace in traces:
        metrics = parsed_by_key.get((trace.task_id, trace.trial_idx))
        records.append(attributor.attribute(trace, metrics))

    target_path = Path(output_path) if output_path is not None else (store.run_dir / "attributions.jsonl")
    out_path = save_attributions(records, target_path)
    return records, out_path
