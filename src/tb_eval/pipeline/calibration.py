"""Human annotation export (with blind mode) and LLM-judge calibration metrics."""

from __future__ import annotations

import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from tb_eval.harness.trace_store import TraceStore
from tb_eval.pipeline.attributor import load_attributions
from tb_eval.schemas import (
    AttributionRecord,
    CalibrationReport,
    HumanCalibrationItem,
    TrialTrace,
)


def _summarize_trace_steps(trace: TrialTrace, *, max_steps_shown: int = 30) -> List[str]:
    lines: List[str] = []
    for step in trace.steps[:max_steps_shown]:
        if step.parse_error:
            lines.append(
                f"#{step.step_idx:02d} [PARSE_ERROR:{step.tool_name}] {step.parse_error[:160]}"
            )
        elif step.tool_name == "finish":
            summary = str(step.tool_args.get("summary", "")).replace("\n", " ")[:180]
            lines.append(f"#{step.step_idx:02d} [finish] {summary}")
        else:
            cmd = str(step.tool_args.get("command", "")).replace("\n", " ")[:180]
            obs = step.observation.replace("\n", " ")[:140]
            lines.append(
                f"#{step.step_idx:02d} [bash exit={step.exit_code}] `{cmd}` -> {obs}"
            )
    if len(trace.steps) > max_steps_shown:
        lines.append(f"... ({len(trace.steps) - max_steps_shown} more steps omitted)")
    return lines


def _extract_verifier_tail(trace: TrialTrace, max_chars: int = 1500) -> str:
    stdout = (trace.outcome.verifier_stdout or "").strip()
    stderr = (trace.outcome.verifier_stderr or "").strip()
    combined = f"{stdout}\n[stderr]\n{stderr}".strip() if stderr else stdout
    if len(combined) > max_chars:
        return "... [truncated] ...\n" + combined[-max_chars:]
    return combined


def export_calibration_set(
    runs_dir: str | Path,
    run_id: str,
    output_path: str | Path,
    *,
    blind: bool = False,
    include_passed: bool = False,
    max_items: Optional[int] = None,
    seed: int = 42,
) -> Tuple[List[HumanCalibrationItem], Path]:
    """Export failed (or sampled) traces into a readable human-annotation JSONL file.

    When `blind=True`, all judge predictions are stripped (`None`) to avoid anchoring bias.
    """
    store = TraceStore(runs_dir=runs_dir, run_id=run_id)
    traces = store.load_traces(skip_corrupted=True)
    attributions = load_attributions(store.run_dir / "attributions.jsonl")
    attr_by_key = {(a.task_id, a.trial_idx): a for a in attributions}

    candidates = [t for t in traces if include_passed or not t.outcome.resolved]
    candidates.sort(key=lambda t: (t.task_id, t.trial_idx))

    if max_items is not None and max_items > 0 and len(candidates) > max_items:
        rng = random.Random(seed)
        sampled_indices = sorted(rng.sample(range(len(candidates)), max_items))
        candidates = [candidates[i] for i in sampled_indices]

    items: List[HumanCalibrationItem] = []
    for trace in candidates:
        attr = attr_by_key.get((trace.task_id, trace.trial_idx))
        item_id = f"{trace.run_id}__{trace.task_id}__t{trace.trial_idx}"

        judge_cat: Optional[str] = None
        judge_step: Optional[int] = None
        judge_rc: Optional[str] = None
        judge_checks: Optional[Dict[str, bool]] = None

        if not blind and attr is not None:
            judge_cat = attr.final_category.value if attr.final_category else "passed"
            judge_step = attr.decisive_error_step
            judge_rc = attr.root_cause_summary
            judge_checks = dict(attr.process_checks)

        items.append(
            HumanCalibrationItem(
                item_id=item_id,
                run_id=trace.run_id,
                task_id=trace.task_id,
                trial_idx=trace.trial_idx,
                resolved=trace.outcome.resolved,
                termination_reason=trace.outcome.termination_reason,
                instruction_summary=(trace.instruction or "")[:600],
                key_steps_summary=_summarize_trace_steps(trace),
                verifier_tail=_extract_verifier_tail(trace),
                blinded=blind,
                judge_category=judge_cat,
                judge_decisive_step=judge_step,
                judge_root_cause=judge_rc,
                judge_process_checks=judge_checks,
                human_category=None,
                human_decisive_step=None,
                human_notes="",
            )
        )

    out_path = Path(output_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".jsonl.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        for item in items:
            fh.write(item.model_dump_json() + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, out_path)
    return items, out_path


def load_calibration_items(path: str | Path) -> List[HumanCalibrationItem]:
    """Load HumanCalibrationItem records from a JSONL file."""
    file_path = Path(path).expanduser().resolve()
    if not file_path.is_file():
        raise FileNotFoundError(f"Calibration file not found: {file_path}")
    items: List[HumanCalibrationItem] = []
    with file_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                items.append(HumanCalibrationItem.model_validate_json(stripped))
    return items


def compute_cohens_kappa(
    human_labels: Sequence[str], judge_labels: Sequence[str]
) -> Optional[float]:
    """Compute exact Cohen's kappa between two aligned categorical label sequences."""
    if len(human_labels) != len(judge_labels):
        raise ValueError("human_labels and judge_labels must have equal length")
    n = len(human_labels)
    if n == 0:
        return None

    po = sum(1 for h, j in zip(human_labels, judge_labels) if h == j) / n
    human_counts = Counter(human_labels)
    judge_counts = Counter(judge_labels)
    all_labels = set(human_counts.keys()) | set(judge_counts.keys())
    pe = sum((human_counts[c] / n) * (judge_counts[c] / n) for c in all_labels)

    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(po - 1.0) < 1e-12 else 0.0

    return round((po - pe) / (1.0 - pe), 6)


def evaluate_calibration(
    calibration_path: str | Path,
    *,
    runs_dir: Optional[str | Path] = None,
    attributions_path: Optional[str | Path] = None,
) -> CalibrationReport:
    """Compare human annotations against LLM judge predictions and return calibration metrics.

    Supports both:
    - explicit `attributions_path` (takes precedence so one human-annotated file can be scored
      against multiple judge attribution files, e.g., `all_at_once` vs `binary_search`), and
    - blind-exported files automatically joined back to `runs/<run_id>/attributions.jsonl`
      when `runs_dir` is supplied.
    """
    items = load_calibration_items(calibration_path)
    attr_cache: Dict[str, Dict[Tuple[str, int], AttributionRecord]] = {}

    explicit_by_full_key: Dict[Tuple[str, str, int], AttributionRecord] = {}
    explicit_by_task_key: Dict[Tuple[str, int], AttributionRecord] = {}
    if attributions_path is not None:
        explicit_file = Path(attributions_path).expanduser().resolve()
        if not explicit_file.is_file():
            raise FileNotFoundError(f"Attributions file not found: {explicit_file}")
        explicit_records = load_attributions(explicit_file)
        for rec in explicit_records:
            explicit_by_full_key[(rec.run_id, rec.task_id, rec.trial_idx)] = rec
            explicit_by_task_key[(rec.task_id, rec.trial_idx)] = rec

    def _lookup_attribution(run_id: str, task_id: str, trial_idx: int) -> Optional[AttributionRecord]:
        if attributions_path is not None:
            return explicit_by_full_key.get((run_id, task_id, trial_idx)) or explicit_by_task_key.get(
                (task_id, trial_idx)
            )
        if runs_dir is None:
            return None
        if run_id not in attr_cache:
            attr_path = Path(runs_dir).expanduser().resolve() / run_id / "attributions.jsonl"
            records = load_attributions(attr_path)
            attr_cache[run_id] = {(r.task_id, r.trial_idx): r for r in records}
        return attr_cache[run_id].get((task_id, trial_idx))

    human_cats: List[str] = []
    judge_cats: List[str] = []
    confusion: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))

    step_total = 0
    step_exact = 0
    step_within_1 = 0
    disagreements: List[Dict[str, Any]] = []

    matched_attrs: List[AttributionRecord] = []

    for item in items:
        if item.human_category is None or not item.human_category.strip():
            continue

        human_cat = item.human_category.strip()
        attr = _lookup_attribution(item.run_id, item.task_id, item.trial_idx)

        if attributions_path is not None:
            if attr is None:
                raise ValueError(
                    f"Item '{item.item_id}' could not be matched in attributions file '{attributions_path}'."
                )
            judge_cat = attr.final_category.value if attr.final_category else "passed"
            judge_step = attr.decisive_error_step
            judge_rc = attr.root_cause_summary
        else:
            judge_cat = item.judge_category.strip() if item.judge_category else None
            judge_step = item.judge_decisive_step
            judge_rc = item.judge_root_cause

            if judge_cat is None:
                if attr is None:
                    raise ValueError(
                        f"Item '{item.item_id}' has no inline judge_category (blinded export) "
                        "and could not be resolved from attributions.jsonl. Pass --attributions "
                        "or --runs-dir pointing to the analyzed run directory."
                    )
                judge_cat = attr.final_category.value if attr.final_category else "passed"
                if judge_step is None:
                    judge_step = attr.decisive_error_step
                if judge_rc is None:
                    judge_rc = attr.root_cause_summary

        if attr is not None:
            matched_attrs.append(attr)

        human_cats.append(human_cat)
        judge_cats.append(judge_cat)
        confusion[human_cat][judge_cat] += 1

        step_mismatch = False
        if item.human_decisive_step is not None and judge_step is not None:
            step_total += 1
            diff = abs(item.human_decisive_step - judge_step)
            if diff == 0:
                step_exact += 1
            if diff <= 1:
                step_within_1 += 1
            else:
                step_mismatch = True

        if human_cat != judge_cat or step_mismatch:
            disagreements.append(
                {
                    "item_id": item.item_id,
                    "task_id": item.task_id,
                    "trial_idx": item.trial_idx,
                    "human_category": human_cat,
                    "judge_category": judge_cat,
                    "human_decisive_step": item.human_decisive_step,
                    "judge_decisive_step": judge_step,
                    "human_notes": item.human_notes,
                    "judge_root_cause": judge_rc or "",
                }
            )

    annotated_count = len(human_cats)
    exact_agreement = (
        round(sum(1 for h, j in zip(human_cats, judge_cats) if h == j) / annotated_count, 6)
        if annotated_count > 0
        else 0.0
    )
    kappa = compute_cohens_kappa(human_cats, judge_cats)

    confusion_plain: Dict[str, Dict[str, int]] = {
        h_label: dict(sorted(j_map.items()))
        for h_label, j_map in sorted(confusion.items())
    }

    avg_judge_cost: Optional[float] = None
    avg_judge_tokens: Optional[float] = None
    avg_bs_rounds: Optional[float] = None
    avg_judge_latency: Optional[float] = None
    if matched_attrs:
        n_attr = len(matched_attrs)
        avg_judge_cost = round(sum(a.judge_cost_usd for a in matched_attrs) / n_attr, 6)
        avg_judge_tokens = round(
            sum(a.judge_prompt_tokens + a.judge_completion_tokens for a in matched_attrs) / n_attr,
            2,
        )
        avg_bs_rounds = round(sum(a.binary_search_rounds for a in matched_attrs) / n_attr, 3)
        avg_judge_latency = round(sum(a.judge_latency_ms for a in matched_attrs) / n_attr, 2)

    return CalibrationReport(
        total_items=len(items),
        annotated_items=annotated_count,
        exact_category_agreement=exact_agreement,
        cohens_kappa=kappa,
        confusion_matrix=confusion_plain,
        step_annotated_items=step_total,
        step_exact_accuracy=round(step_exact / step_total, 6) if step_total > 0 else None,
        step_within_1_accuracy=round(step_within_1 / step_total, 6) if step_total > 0 else None,
        avg_judge_cost_usd=avg_judge_cost,
        avg_judge_tokens=avg_judge_tokens,
        avg_binary_search_rounds=avg_bs_rounds,
        avg_judge_latency_ms=avg_judge_latency,
        disagreements=disagreements,
    )
