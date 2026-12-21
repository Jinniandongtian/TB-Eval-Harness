"""Unit tests for human calibration export (including blind mode) and Cohen's kappa."""

from __future__ import annotations

from pathlib import Path

import pytest

from tb_eval.harness.trace_store import TraceStore
from tb_eval.pipeline.attributor import save_attributions
from tb_eval.pipeline.calibration import (
    compute_cohens_kappa,
    evaluate_calibration,
    export_calibration_set,
    load_calibration_items,
)
from tb_eval.schemas import (
    AttributionRecord,
    FailureCategory,
    OutcomeRecord,
    StepRecord,
    TrialTrace,
)


def _seed_run_for_calibration(runs_dir: Path, run_id: str) -> None:
    store = TraceStore(runs_dir=runs_dir, run_id=run_id)
    attrs = []
    specs = [
        ("t1", False, FailureCategory.MISUNDERSTOOD_SPEC, 2),
        ("t2", False, FailureCategory.WRONG_DIAGNOSIS, 5),
        ("t3", False, FailureCategory.PARTIAL_FIX, 4),
        ("t4", False, FailureCategory.WRONG_DIAGNOSIS, 3),
        ("t5", True, None, None),
    ]
    for tid, resolved, cat, dstep in specs:
        store.append_trace(
            TrialTrace(
                run_id=run_id,
                task_id=tid,
                trial_idx=0,
                agent_name="whitebox_bash",
                scaffold_version="v1",
                model_name="mock",
                prompt_hash="h",
                instruction=f"Solve {tid}",
                outcome=OutcomeRecord(
                    resolved=resolved,
                    verifier_exit_code=0 if resolved else 1,
                    verifier_stdout="ok" if resolved else f"fail {tid}",
                    termination_reason="agent_finish",
                ),
                steps=[
                    StepRecord(
                        step_idx=1,
                        tool_name="execute_bash",
                        tool_args={"command": "ls"},
                        observation="Exit code: 0\nfiles",
                        exit_code=0,
                    )
                ],
            )
        )
        attrs.append(
            AttributionRecord(
                run_id=run_id,
                task_id=tid,
                trial_idx=0,
                resolved=resolved,
                attribution_level="passed" if resolved else "llm",
                final_category=cat,
                decisive_error_step=dstep,
                root_cause_summary=f"Judge summary for {tid}",
                process_checks={
                    "inspected_before_edit": True,
                    "verified_before_finish": resolved,
                    "no_blind_retries": True,
                    "minimal_redundancy": True,
                },
                process_score=1.0 if resolved else 0.75,
            )
        )
    save_attributions(attrs, store.run_dir / "attributions.jsonl")


def test_cohens_kappa_numerical_accuracy() -> None:
    # Hand-verified textbook example:
    # Human: A, A, A, B, B, B, C, C  (counts: A=3, B=3, C=2; N=8)
    # Judge: A, A, B, B, B, C, C, C  (counts: A=2, B=3, C=3; N=8)
    # Matches: 6/8 = 0.75
    # pe = (3/8)*(2/8) + (3/8)*(3/8) + (2/8)*(3/8) = (6 + 9 + 6) / 64 = 21/64 = 0.328125
    # kappa = (0.75 - 0.328125) / (1 - 0.328125) = 0.421875 / 0.671875 = 27 / 43 ≈ 0.627907
    human = ["A", "A", "A", "B", "B", "B", "C", "C"]
    judge = ["A", "A", "B", "B", "B", "C", "C", "C"]
    kappa = compute_cohens_kappa(human, judge)
    assert kappa == pytest.approx(27 / 43, abs=1e-6)

    # Perfect agreement across multiple classes -> 1.0
    assert compute_cohens_kappa(["A", "B", "C"], ["A", "B", "C"]) == 1.0

    # Degenerate single-class perfect agreement -> 1.0
    assert compute_cohens_kappa(["A", "A"], ["A", "A"]) == 1.0

    # Empty -> None
    assert compute_cohens_kappa([], []) is None


def test_blind_export_hides_judge_and_evaluate_joins_attributions(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    _seed_run_for_calibration(runs_dir, "run_cal")

    # 1. Blind export excludes passed by default and hides all judge predictions
    blind_path = tmp_path / "calib_blind.jsonl"
    items, _ = export_calibration_set(
        runs_dir, "run_cal", blind_path, blind=True, include_passed=False
    )
    assert len(items) == 4  # t1..t4 only (t5 passed)
    for item in items:
        assert item.blinded is True
        assert item.judge_category is None
        assert item.judge_decisive_step is None
        assert item.judge_root_cause is None
        assert item.judge_process_checks is None

    # 2. Simulate human annotator filling labels into the blind JSONL
    # t1: exact cat + exact step (2 vs 2)
    # t2: exact cat + step off by 1 (6 vs 5 -> within ±1!)
    # t3: category mismatch (misunderstood_spec vs partial_fix) + exact step (4 vs 4)
    # t4: exact cat + step off by 3 (6 vs 3 -> step mismatch!)
    human_labels = {
        "t1": ("misunderstood_spec", 2, "clear spec miss"),
        "t2": ("wrong_diagnosis", 6, "off by one step"),
        "t3": ("misunderstood_spec", 4, "judge called partial_fix"),
        "t4": ("wrong_diagnosis", 6, "step disagreed"),
    }
    loaded = load_calibration_items(blind_path)
    annotated_lines = []
    for item in loaded:
        h_cat, h_step, note = human_labels[item.task_id]
        updated = item.model_copy(
            update={
                "human_category": h_cat,
                "human_decisive_step": h_step,
                "human_notes": note,
            }
        )
        annotated_lines.append(updated.model_dump_json())
    blind_path.write_text("\n".join(annotated_lines) + "\n", encoding="utf-8")

    # 3. Evaluate calibration joins back to runs/run_cal/attributions.jsonl automatically
    report = evaluate_calibration(blind_path, runs_dir=runs_dir)
    assert report.total_items == 4
    assert report.annotated_items == 4
    assert report.exact_category_agreement == pytest.approx(0.75)
    assert report.cohens_kappa is not None
    # Human counts: misunderstood_spec=2, wrong_diagnosis=2; Judge counts: misunderstood_spec=1, wrong_diagnosis=2, partial_fix=1
    # pe = (2/4)*(1/4) + (2/4)*(2/4) + (0)*(1/4) = 2/16 + 4/16 = 6/16 = 0.375
    # kappa = (0.75 - 0.375) / (1 - 0.375) = 0.375 / 0.625 = 0.6
    assert report.cohens_kappa == pytest.approx(0.6, abs=1e-6)
    assert report.confusion_matrix["misunderstood_spec"]["partial_fix"] == 1
    assert report.step_annotated_items == 4
    assert report.step_exact_accuracy == pytest.approx(0.5)     # t1, t3
    assert report.step_within_1_accuracy == pytest.approx(0.75)  # t1, t2, t3
    disagreed_tasks = {d["task_id"] for d in report.disagreements}
    assert disagreed_tasks == {"t3", "t4"}


def test_evaluate_calibration_explicit_attributions_and_judge_overhead(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    _seed_run_for_calibration(runs_dir, "run_cmp")

    # Export blind calibration file and annotate t1..t4
    blind_path = tmp_path / "human_annotated.jsonl"
    export_calibration_set(runs_dir, "run_cmp", blind_path, blind=True)
    human_labels = {
        "t1": ("misunderstood_spec", 2),
        "t2": ("wrong_diagnosis", 6),
        "t3": ("misunderstood_spec", 4),
        "t4": ("wrong_diagnosis", 6),
    }
    loaded = load_calibration_items(blind_path)
    blind_path.write_text(
        "\n".join(
            item.model_copy(
                update={
                    "human_category": human_labels[item.task_id][0],
                    "human_decisive_step": human_labels[item.task_id][1],
                }
            ).model_dump_json()
            for item in loaded
        )
        + "\n",
        encoding="utf-8",
    )

    # Save a separate binary_search attributions file with perfect localization & higher cost/rounds
    bs_attrs = [
        AttributionRecord(
            run_id="run_cmp",
            task_id=tid,
            trial_idx=0,
            resolved=False,
            attribution_level="llm",
            attribution_mode="binary_search",
            final_category=FailureCategory(cat),
            decisive_error_step=step,
            root_cause_summary=f"BS summary for {tid}",
            process_score=0.75,
            judge_model="mock-judge",
            judge_prompt_tokens=800,
            judge_completion_tokens=200,
            judge_cost_usd=0.004,
            judge_latency_ms=120.0,
            binary_search_rounds=3,
        )
        for tid, (cat, step) in human_labels.items()
    ]
    bs_path = runs_dir / "run_cmp" / "attributions_binary_search.jsonl"
    save_attributions(bs_attrs, bs_path)

    # Score the exact same human file against the explicit binary_search file
    report_bs = evaluate_calibration(blind_path, attributions_path=bs_path)
    assert report_bs.exact_category_agreement == pytest.approx(1.0)
    assert report_bs.cohens_kappa == pytest.approx(1.0)
    assert report_bs.step_exact_accuracy == pytest.approx(1.0)
    assert report_bs.step_within_1_accuracy == pytest.approx(1.0)
    assert report_bs.avg_judge_cost_usd == pytest.approx(0.004)
    assert report_bs.avg_judge_tokens == pytest.approx(1000.0)
    assert report_bs.avg_binary_search_rounds == pytest.approx(3.0)
    assert report_bs.avg_judge_latency_ms == pytest.approx(120.0)

