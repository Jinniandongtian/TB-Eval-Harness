"""Stage 4-A: Multi-dimensional metric aggregation (pass^k, pass@k, efficiency, cost) and ablation comparison."""

from __future__ import annotations

import math
import os
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from tb_eval.harness.trace_store import TraceStore
from tb_eval.pipeline.attributor import load_attributions
from tb_eval.pipeline.parser import load_parsed_metrics, parse_trace
from tb_eval.schemas import (
    AttributionRecord,
    ParsedTraceMetrics,
    RunComparisonReport,
    RunPairwiseDiff,
    RunSummaryMetrics,
    TrialTrace,
)


def compute_pass_pow_k(task_outcomes: Dict[str, List[bool]]) -> Dict[int, float]:
    """Compute exact tau-bench reliability metric pass^k = E[C(c, k) / C(n, k)]."""
    if not task_outcomes:
        return {}
    max_n = max((len(v) for v in task_outcomes.values()), default=0)
    result: Dict[int, float] = {}
    for k in range(1, max_n + 1):
        eligible = [outcomes for outcomes in task_outcomes.values() if len(outcomes) >= k]
        if not eligible:
            continue
        vals = [
            math.comb(sum(1 for ok in outs if ok), k) / math.comb(len(outs), k)
            for outs in eligible
        ]
        result[k] = round(sum(vals) / len(vals), 6)
    return result


def compute_pass_at_k(task_outcomes: Dict[str, List[bool]]) -> Dict[int, float]:
    """Compute exact pass@k = E[1 - C(n - c, k) / C(n, k)]."""
    if not task_outcomes:
        return {}
    max_n = max((len(v) for v in task_outcomes.values()), default=0)
    result: Dict[int, float] = {}
    for k in range(1, max_n + 1):
        eligible = [outcomes for outcomes in task_outcomes.values() if len(outcomes) >= k]
        if not eligible:
            continue
        vals = [
            1.0 - (math.comb(len(outs) - sum(1 for ok in outs if ok), k) / math.comb(len(outs), k))
            for outs in eligible
        ]
        result[k] = round(sum(vals) / len(vals), 6)
    return result


def build_run_summary(
    runs_dir: str | Path,
    run_id: str,
    *,
    attributions_path: Optional[str | Path] = None,
) -> Tuple[
    RunSummaryMetrics,
    List[TrialTrace],
    List[ParsedTraceMetrics],
    List[AttributionRecord],
]:
    """Aggregate all artifacts under `runs/<run_id>/` into RunSummaryMetrics."""
    store = TraceStore(runs_dir=runs_dir, run_id=run_id)
    snapshot = store.load_config_snapshot()
    traces = store.load_traces(skip_corrupted=True)
    traces.sort(key=lambda t: (t.task_id, t.trial_idx))

    parsed_list = load_parsed_metrics(store.run_dir / "parsed_metrics.jsonl")
    parsed_by_key = {(m.task_id, m.trial_idx): m for m in parsed_list}
    # Ensure every trace has parsed metrics even if `reporter` is invoked standalone.
    aligned_parsed: List[ParsedTraceMetrics] = []
    for trace in traces:
        m = parsed_by_key.get((trace.task_id, trace.trial_idx)) or parse_trace(trace)
        aligned_parsed.append(m)

    attr_file = Path(attributions_path) if attributions_path is not None else (store.run_dir / "attributions.jsonl")
    attributions = load_attributions(attr_file)
    attr_by_key = {(a.task_id, a.trial_idx): a for a in attributions}

    total_trials = len(traces)
    task_outcomes: Dict[str, List[bool]] = defaultdict(list)
    for t in traces:
        task_outcomes[t.task_id].append(bool(t.outcome.resolved))

    resolved_trials = sum(1 for t in traces if t.outcome.resolved)
    infra_trials = sum(1 for t in traces if t.outcome.termination_reason == "infra_error")
    effective_denom = total_trials - infra_trials

    resolved_rate = round(resolved_trials / total_trials, 6) if total_trials > 0 else 0.0
    effective_resolved_rate = (
        round(resolved_trials / effective_denom, 6) if effective_denom > 0 else 0.0
    )

    step_counts = [m.total_steps for m in aligned_parsed]
    avg_steps = round(sum(step_counts) / total_trials, 3) if total_trials > 0 else 0.0
    median_steps = round(float(statistics.median(step_counts)), 3) if step_counts else 0.0
    avg_err_ratio = (
        round(sum(m.error_step_ratio for m in aligned_parsed) / total_trials, 4)
        if total_trials > 0
        else 0.0
    )
    total_parse_errors = sum(m.parse_error_count for m in aligned_parsed)
    verify_rate = (
        round(sum(1 for m in aligned_parsed if m.did_verify_before_finish) / total_trials, 4)
        if total_trials > 0
        else 0.0
    )
    loop_rate = (
        round(sum(1 for m in aligned_parsed if m.loop_detected) / total_trials, 4)
        if total_trials > 0
        else 0.0
    )

    term_counts = dict(sorted(Counter(t.outcome.termination_reason for t in traces).items()))

    # Process scores & failure distribution from attributions
    proc_scores_all: List[float] = []
    proc_scores_passed: List[float] = []
    proc_scores_failed: List[float] = []
    failure_counter: Counter[str] = Counter()
    total_judge_cost = 0.0

    for t in traces:
        attr = attr_by_key.get((t.task_id, t.trial_idx))
        if attr is not None:
            proc_scores_all.append(attr.process_score)
            if attr.resolved:
                proc_scores_passed.append(attr.process_score)
            else:
                proc_scores_failed.append(attr.process_score)
                if attr.final_category is not None:
                    failure_counter[attr.final_category.value] += 1
            total_judge_cost += attr.judge_cost_usd

    avg_proc = (
        round(sum(proc_scores_all) / len(proc_scores_all), 4) if proc_scores_all else 0.0
    )
    avg_proc_passed = (
        round(sum(proc_scores_passed) / len(proc_scores_passed), 4)
        if proc_scores_passed
        else None
    )
    avg_proc_failed = (
        round(sum(proc_scores_failed) / len(proc_scores_failed), 4)
        if proc_scores_failed
        else None
    )

    total_prompt = sum(t.total_prompt_tokens for t in traces)
    total_completion = sum(t.total_completion_tokens for t in traces)
    total_cost = round(sum(t.estimated_cost_usd for t in traces), 6)
    avg_cost = round(total_cost / total_trials, 6) if total_trials > 0 else 0.0
    cost_per_resolved = (
        round(total_cost / resolved_trials, 6) if resolved_trials > 0 else None
    )
    avg_wall = (
        round(sum(t.wall_time_s for t in traces) / total_trials, 3)
        if total_trials > 0
        else 0.0
    )

    first_trace = traces[0] if traces else None
    summary = RunSummaryMetrics(
        run_id=run_id,
        agent_name=snapshot.agent_name if snapshot else (first_trace.agent_name if first_trace else "unknown"),
        scaffold_version=snapshot.scaffold_version if snapshot else (first_trace.scaffold_version if first_trace else "unknown"),
        model_name=snapshot.model_name if snapshot else (first_trace.model_name if first_trace else "unknown"),
        model_id=snapshot.model_id if snapshot else (first_trace.model_name if first_trace else "unknown"),
        prompt_hash=snapshot.prompt_hash if snapshot else (first_trace.prompt_hash if first_trace else ""),
        git_commit=snapshot.git_commit if snapshot else "unknown",
        max_steps=snapshot.max_steps if snapshot else None,
        num_trials_configured=snapshot.num_trials if snapshot else None,
        total_trials=total_trials,
        unique_tasks=len(task_outcomes),
        resolved_trials=resolved_trials,
        infra_error_trials=infra_trials,
        resolved_rate=resolved_rate,
        effective_resolved_rate=effective_resolved_rate,
        pass_pow_k=compute_pass_pow_k(task_outcomes),
        pass_at_k=compute_pass_at_k(task_outcomes),
        avg_steps=avg_steps,
        median_steps=median_steps,
        avg_error_step_ratio=avg_err_ratio,
        total_parse_errors=total_parse_errors,
        verify_before_finish_rate=verify_rate,
        loop_rate=loop_rate,
        avg_process_score=avg_proc,
        avg_process_score_passed=avg_proc_passed,
        avg_process_score_failed=avg_proc_failed,
        termination_counts=term_counts,
        total_prompt_tokens=total_prompt,
        total_completion_tokens=total_completion,
        total_cost_usd=total_cost,
        avg_cost_per_trial_usd=avg_cost,
        cost_per_resolved_usd=cost_per_resolved,
        total_judge_cost_usd=round(total_judge_cost, 6),
        avg_wall_time_s=avg_wall,
        failure_category_counts=dict(sorted(failure_counter.items(), key=lambda kv: (-kv[1], kv[0]))),
    )
    return summary, traces, aligned_parsed, attributions


def render_run_report_markdown(
    summary: RunSummaryMetrics,
    traces: Sequence[TrialTrace],
    parsed_list: Sequence[ParsedTraceMetrics],
    attributions: Sequence[AttributionRecord],
) -> str:
    """Render a multi-dimensional Markdown evaluation & diagnosis report."""
    parsed_by_key = {(m.task_id, m.trial_idx): m for m in parsed_list}
    attr_by_key = {(a.task_id, a.trial_idx): a for a in attributions}

    lines: List[str] = [
        f"# Evaluation Report: `{summary.run_id}`",
        "",
        "## 1. Experiment Fingerprint",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| Run ID | `{summary.run_id}` |",
        f"| Agent / Scaffold | `{summary.agent_name}@{summary.scaffold_version}` |",
        f"| Model | `{summary.model_name}` (`{summary.model_id}`) |",
        f"| Prompt Hash (SHA-256) | `{summary.prompt_hash[:16]}` |",
        f"| Git Commit | `{summary.git_commit[:12]}` |",
        f"| Max Steps Budget | `{summary.max_steps if summary.max_steps is not None else 'N/A'}` |",
        f"| Unique Tasks / Total Trials | `{summary.unique_tasks}` tasks / `{summary.total_trials}` trials |",
        "",
        "## 2. Outcome & Reliability Metrics",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Resolved Rate (Full Denominator) | **{summary.resolved_rate * 100:.1f}%** ({summary.resolved_trials}/{summary.total_trials}) |",
        f"| Effective Resolved Rate (Excl. Infra) | **{summary.effective_resolved_rate * 100:.1f}%** (infra errors: {summary.infra_error_trials}) |",
    ]

    if summary.pass_pow_k:
        lines.append("")
        lines.append("### Reliability Curve (`pass^k` vs `pass@k`)")
        lines.append("")
        lines.append("| k | `pass^k` (All k succeed) | `pass@k` (At least 1 succeeds) |")
        lines.append("| ---: | ---: | ---: |")
        for k in sorted(summary.pass_pow_k.keys()):
            pk_pow = summary.pass_pow_k[k] * 100.0
            pk_at = summary.pass_at_k.get(k, 0.0) * 100.0
            lines.append(f"| {k} | {pk_pow:.2f}% | {pk_at:.2f}% |")

    cost_per_res_str = (
        f"\\${summary.cost_per_resolved_usd:.4f}"
        if summary.cost_per_resolved_usd is not None
        else "N/A"
    )
    proc_passed_str = (
        f"{summary.avg_process_score_passed:.2f}"
        if summary.avg_process_score_passed is not None
        else "N/A"
    )
    proc_failed_str = (
        f"{summary.avg_process_score_failed:.2f}"
        if summary.avg_process_score_failed is not None
        else "N/A"
    )

    lines.extend(
        [
            "",
            "## 3. Process Efficiency & Cost",
            "",
            "| Dimension | Metric | Value |",
            "| --- | --- | --- |",
            f"| Efficiency | Avg / Median Steps | {summary.avg_steps:.2f} / {summary.median_steps:.1f} |",
            f"| Process | Avg Error Step Ratio | {summary.avg_error_step_ratio * 100:.1f}% |",
            f"| Process | Total Parse Errors | {summary.total_parse_errors} |",
            f"| Process | Verify-Before-Finish Rate | {summary.verify_before_finish_rate * 100:.1f}% |",
            f"| Process | Infinite Loop Rate | {summary.loop_rate * 100:.1f}% |",
            f"| Process | Avg Process Score (All / Pass / Fail) | {summary.avg_process_score:.2f} / {proc_passed_str} / {proc_failed_str} |",
            f"| Cost | Total Tokens (Prompt / Completion) | {summary.total_prompt_tokens:,} / {summary.total_completion_tokens:,} |",
            f"| Cost | Avg Cost per Trial | \\${summary.avg_cost_per_trial_usd:.4f} (total: \\${summary.total_cost_usd:.4f}) |",
            f"| Cost | Cost per Resolved Task | {cost_per_res_str} |",
            f"| Cost | Judge Attribution Cost | \\${summary.total_judge_cost_usd:.4f} |",
            f"| Latency | Avg Wall-Clock Time | {summary.avg_wall_time_s:.1f}s |",
            "",
            "### Termination Reasons",
            "",
            "| Termination Reason | Count | Share |",
            "| --- | ---: | ---: |",
        ]
    )

    for reason, cnt in summary.termination_counts.items():
        pct = (cnt / summary.total_trials * 100.0) if summary.total_trials else 0.0
        lines.append(f"| `{reason}` | {cnt} | {pct:.1f}% |")

    lines.extend(["", "## 4. Failure Category Distribution", ""])
    failed_total = sum(summary.failure_category_counts.values())
    if failed_total == 0:
        lines.append("No failed trials recorded in this run.")
    else:
        lines.append("| Failure Category | Count | Share of Failures |")
        lines.append("| --- | ---: | ---: |")
        for cat, cnt in summary.failure_category_counts.items():
            pct = cnt / failed_total * 100.0
            lines.append(f"| `{cat}` | {cnt} | {pct:.1f}% |")

    lines.extend(
        [
            "",
            "## 5. Per-Task Breakdown",
            "",
            "| Task ID | Trial | Result | Steps | Verified | Loop | Process Score | Category | Decisive Step | Cost | Time (s) |",
            "| --- | ---: | :---: | ---: | :---: | :---: | ---: | --- | ---: | ---: | ---: |",
        ]
    )

    for trace in traces:
        key = (trace.task_id, trace.trial_idx)
        m = parsed_by_key.get(key)
        a = attr_by_key.get(key)
        res_str = "PASS" if trace.outcome.resolved else "FAIL"
        steps_str = str(m.total_steps if m else len(trace.steps))
        ver_str = "Yes" if (m and m.did_verify_before_finish) else "No"
        loop_str = f"Yes (@{m.loop_start_step})" if (m and m.loop_detected) else "No"
        pscore_str = f"{a.process_score:.2f}" if a else "-"
        cat_str = (
            a.final_category.value
            if (a and a.final_category)
            else ("passed" if trace.outcome.resolved else "-")
        )
        dstep_str = str(a.decisive_error_step) if (a and a.decisive_error_step is not None) else "-"
        lines.append(
            f"| `{trace.task_id}` | {trace.trial_idx} | {res_str} | {steps_str} | "
            f"{ver_str} | {loop_str} | {pscore_str} | `{cat_str}` | {dstep_str} | "
            f"\\${trace.estimated_cost_usd:.4f} | {trace.wall_time_s:.1f} |"
        )

    lines.append("")
    return "\n".join(lines)


def _write_atomic(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        fh.write(content)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)
    return path


def generate_run_report(
    runs_dir: str | Path,
    run_id: str,
    *,
    attributions_path: Optional[str | Path] = None,
) -> Tuple[RunSummaryMetrics, Path, Path]:
    """Generate and persist `runs/<run_id>/summary.json` and `runs/<run_id>/report.md`."""
    summary, traces, parsed_list, attributions = build_run_summary(
        runs_dir, run_id, attributions_path=attributions_path
    )
    run_dir = Path(runs_dir).expanduser().resolve() / run_id
    summary_path = _write_atomic(
        run_dir / "summary.json", summary.model_dump_json(indent=2) + "\n"
    )
    report_md = render_run_report_markdown(summary, traces, parsed_list, attributions)
    report_path = _write_atomic(run_dir / "report.md", report_md)
    return summary, summary_path, report_path


def _per_task_resolved_map(traces: Sequence[TrialTrace]) -> Dict[str, bool]:
    grouped: Dict[str, List[bool]] = defaultdict(list)
    for t in traces:
        grouped[t.task_id].append(bool(t.outcome.resolved))
    return {
        tid: (sum(1 for ok in outs if ok) / len(outs)) >= 0.5
        for tid, outs in grouped.items()
        if outs
    }


def compare_runs(
    run_ids: Sequence[str], runs_dir: str | Path
) -> Tuple[RunComparisonReport, str]:
    """Compare multiple runs side-by-side and compute task-level FAIL->PASS / PASS->FAIL diffs."""
    if len(run_ids) < 2:
        raise ValueError("compare_runs requires at least 2 run_ids.")

    summaries: List[RunSummaryMetrics] = []
    task_maps: Dict[str, Dict[str, bool]] = {}

    for rid in run_ids:
        summary, traces, _parsed, _attrs = build_run_summary(runs_dir, rid)
        summaries.append(summary)
        task_maps[rid] = _per_task_resolved_map(traces)

    baseline_id = run_ids[0]
    baseline_summary = summaries[0]
    baseline_map = task_maps[baseline_id]

    pairwise_diffs: List[RunPairwiseDiff] = []
    for cand_summary in summaries[1:]:
        cand_id = cand_summary.run_id
        cand_map = task_maps[cand_id]
        common = sorted(set(baseline_map.keys()) & set(cand_map.keys()))

        improvements: List[str] = []
        regressions: List[str] = []
        both_pass: List[str] = []
        both_fail: List[str] = []

        for tid in common:
            b_ok = baseline_map[tid]
            c_ok = cand_map[tid]
            if not b_ok and c_ok:
                improvements.append(tid)
            elif b_ok and not c_ok:
                regressions.append(tid)
            elif b_ok and c_ok:
                both_pass.append(tid)
            else:
                both_fail.append(tid)

        pairwise_diffs.append(
            RunPairwiseDiff(
                baseline_run_id=baseline_id,
                candidate_run_id=cand_id,
                common_tasks=len(common),
                improvements=improvements,
                regressions=regressions,
                both_pass=both_pass,
                both_fail=both_fail,
                delta_resolved_rate=round(
                    cand_summary.resolved_rate - baseline_summary.resolved_rate, 6
                ),
                delta_avg_steps=round(
                    cand_summary.avg_steps - baseline_summary.avg_steps, 3
                ),
                delta_avg_cost_usd=round(
                    cand_summary.avg_cost_per_trial_usd - baseline_summary.avg_cost_per_trial_usd,
                    6,
                ),
            )
        )

    report = RunComparisonReport(
        run_ids=list(run_ids),
        summaries=summaries,
        pairwise_diffs=pairwise_diffs,
    )
    markdown = render_comparison_markdown(report)
    return report, markdown


def render_comparison_markdown(report: RunComparisonReport) -> str:
    """Render a side-by-side ablation & task-diff Markdown report."""
    lines: List[str] = [
        "# Multi-Run Comparison Report",
        "",
        "## 1. Side-by-Side Metrics",
        "",
        "| Run ID | Agent@Scaffold | Model | Resolved | Effective | `pass^1` | Avg Steps | Verify Rate | Loop Rate | Process Score | Avg Cost | Cost/Resolved |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for s in report.summaries:
        p1 = f"{s.pass_pow_k[1] * 100:.1f}%" if 1 in s.pass_pow_k else "-"
        cpr = f"\\${s.cost_per_resolved_usd:.4f}" if s.cost_per_resolved_usd is not None else "N/A"
        lines.append(
            f"| `{s.run_id}` | `{s.agent_name}@{s.scaffold_version}` | `{s.model_name}` | "
            f"{s.resolved_rate * 100:.1f}% ({s.resolved_trials}/{s.total_trials}) | "
            f"{s.effective_resolved_rate * 100:.1f}% | {p1} | {s.avg_steps:.2f} | "
            f"{s.verify_before_finish_rate * 100:.1f}% | {s.loop_rate * 100:.1f}% | "
            f"{s.avg_process_score:.2f} | \\${s.avg_cost_per_trial_usd:.4f} | {cpr} |"
        )

    # Failure category distribution comparison
    all_cats = sorted(
        {cat for s in report.summaries for cat in s.failure_category_counts.keys()}
    )
    if all_cats:
        lines.extend(["", "## 2. Failure Category Shift", ""])
        header = "| Failure Category | " + " | ".join(f"`{s.run_id}`" for s in report.summaries) + " |"
        sep = "| --- | " + " | ".join("---:" for _ in report.summaries) + " |"
        lines.extend([header, sep])
        for cat in all_cats:
            row = f"| `{cat}` | " + " | ".join(
                str(s.failure_category_counts.get(cat, 0)) for s in report.summaries
            ) + " |"
            lines.append(row)

    lines.extend(["", "## 3. Task-Level Changes (vs Baseline)", ""])
    for diff in report.pairwise_diffs:
        lines.append(
            f"### `{diff.baseline_run_id}` -> `{diff.candidate_run_id}` "
            f"(common tasks: {diff.common_tasks}, "
            f"ΔResolved: {diff.delta_resolved_rate * 100:+.1f}%, "
            f"ΔSteps: {diff.delta_avg_steps:+.2f}, "
            f"ΔCost/trial: \\${diff.delta_avg_cost_usd:+.4f})"
        )
        lines.append("")
        imp = ", ".join(f"`{t}`" for t in diff.improvements) if diff.improvements else "(none)"
        reg = ", ".join(f"`{t}`" for t in diff.regressions) if diff.regressions else "(none)"
        lines.append(f"- **Fixes (`FAIL -> PASS`, {len(diff.improvements)})**: {imp}")
        lines.append(f"- **Regressions (`PASS -> FAIL`, {len(diff.regressions)})**: {reg}")
        lines.append(
            f"- **Unchanged**: {len(diff.both_pass)} both PASS, {len(diff.both_fail)} both FAIL"
        )
        lines.append("")

    return "\n".join(lines)
