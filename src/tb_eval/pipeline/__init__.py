"""Offline trajectory analysis pipeline (Stage 2 Parsing, Stage 3 Attribution, Calibration, Stage 4-A Reporting)."""

from tb_eval.pipeline.attributor import (
    TwoLevelAttributor,
    attribute_run,
    classify_by_rules,
    compute_deterministic_process_checks,
    compute_process_score,
    load_attributions,
    save_attributions,
)
from tb_eval.pipeline.calibration import (
    compute_cohens_kappa,
    evaluate_calibration,
    export_calibration_set,
    load_calibration_items,
)
from tb_eval.pipeline.parser import (
    classify_command_phases,
    classify_step_phases,
    detect_infinite_loop,
    load_parsed_metrics,
    parse_run,
    parse_trace,
    save_parsed_metrics,
)
from tb_eval.pipeline.reporter import (
    build_run_summary,
    compare_runs,
    compute_pass_at_k,
    compute_pass_pow_k,
    generate_run_report,
    render_comparison_markdown,
    render_run_report_markdown,
)

__all__ = [
    "TwoLevelAttributor",
    "attribute_run",
    "build_run_summary",
    "classify_by_rules",
    "classify_command_phases",
    "classify_step_phases",
    "compare_runs",
    "compute_cohens_kappa",
    "compute_deterministic_process_checks",
    "compute_pass_at_k",
    "compute_pass_pow_k",
    "compute_process_score",
    "detect_infinite_loop",
    "evaluate_calibration",
    "export_calibration_set",
    "generate_run_report",
    "load_attributions",
    "load_calibration_items",
    "load_parsed_metrics",
    "parse_run",
    "parse_trace",
    "render_comparison_markdown",
    "render_run_report_markdown",
    "save_attributions",
    "save_parsed_metrics",
]
