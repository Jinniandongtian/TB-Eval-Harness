"""Core Pydantic v2 data contracts shared across all tb-eval modules."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class TaskSpec(BaseModel):
    """Normalized specification of a Terminal-Bench task (Harbor or legacy v1)."""

    task_id: str
    task_dir: str
    instruction: str
    dockerfile_path: str
    solution_script_path: Optional[str] = None
    tests_dir: str
    timeout_sec: int = Field(default=300, gt=0)
    difficulty: Optional[str] = None
    category: Optional[str] = None

    # Extended Harbor / Legacy v1 execution metadata
    build_context_dir: Optional[str] = None
    solution_dir: Optional[str] = None
    test_script_path: Optional[str] = None
    verifier_timeout_sec: int = Field(default=180, gt=0)
    build_timeout_sec: int = Field(default=600, gt=0)
    docker_image: Optional[str] = None
    cpus: Optional[float] = Field(default=None, gt=0)
    memory_mb: Optional[int] = Field(default=None, gt=0)
    tags: List[str] = Field(default_factory=list)
    format_version: Literal["harbor", "legacy_v1"] = "harbor"


class StepRecord(BaseModel):
    """Single step interaction record inside an Agent trial trajectory."""

    step_idx: int = Field(ge=0)
    thought: Optional[str] = None
    tool_name: str
    tool_args: Dict[str, Any] = Field(default_factory=dict)
    observation: str
    exit_code: Optional[int] = None
    parse_error: Optional[str] = None
    prompt_tokens: int = Field(default=0, ge=0)
    cached_prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)

    # Extra metadata for lossless conversation reconstruction & cost accounting
    tool_call_id: Optional[str] = None
    raw_tool_args: Optional[str] = None
    cost_usd: float = Field(default=0.0, ge=0.0)


class OutcomeRecord(BaseModel):
    """Final environment verification outcome for a task execution."""

    resolved: bool
    verifier_exit_code: int
    verifier_stdout: str
    verifier_stderr: str = ""
    termination_reason: Literal[
        "agent_finish", "max_steps", "timeout", "infra_error", "oracle_done"
    ]
    # Phase 2 extension points (partial-credit & verifier diagnostics)
    reward: Optional[float] = None
    verifier_details: Dict[str, Any] = Field(default_factory=dict)


class TrialTrace(BaseModel):
    """Standardized end-to-end execution trace (Stage 1 schema)."""

    run_id: str
    task_id: str
    trial_idx: int = Field(default=0, ge=0)
    agent_name: str
    scaffold_version: str
    model_name: str
    prompt_hash: str
    outcome: OutcomeRecord
    steps: List[StepRecord] = Field(default_factory=list)
    total_prompt_tokens: int = Field(default=0, ge=0)
    total_completion_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    wall_time_s: float = Field(default=0.0, ge=0.0)

    # Preserved context for lossless Single-Step history reconstruction (Stage 4-B)
    instruction: str = ""
    messages: List[Dict[str, Any]] = Field(default_factory=list)


class SingleStepCase(BaseModel):
    """Container-free single-step regression test case (Stage 4-B schema)."""

    case_id: str
    source_run_id: str
    source_task_id: str
    error_category: str
    target_step_idx: int = Field(ge=0)
    history_messages: List[Dict[str, Any]]
    forbidden_tools: List[str] = Field(default_factory=list)
    expected_constraint: str

    # Optional enrichment metadata for deterministic regression checking
    source_trial_idx: int = Field(default=0, ge=0)
    allowed_tools: List[str] = Field(default_factory=list)
    reference_command: Optional[str] = None
    source_parse_error: Optional[str] = None
    notes: str = ""


class SingleStepEvalResult(BaseModel):
    """Result of running a single container-free regression case against an agent."""

    case_id: str
    source_task_id: str
    error_category: str
    expected_constraint: str
    passed: bool
    infra_error: bool = False
    failure_reason: Optional[str] = None
    predicted_tool: str = ""
    predicted_args: Dict[str, Any] = Field(default_factory=dict)
    parse_error: Optional[str] = None
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)


class SingleStepEvalReport(BaseModel):
    """Aggregate report for a container-free `tb-eval single-step run` execution."""

    dataset_path: str
    agent_name: str
    scaffold_version: str
    model_name: str
    prompt_hash: str
    total_cases: int = Field(ge=0)
    passed_cases: int = Field(ge=0)
    infra_error_cases: int = Field(default=0, ge=0)
    pass_rate: float = Field(ge=0.0, le=1.0)
    effective_pass_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    by_constraint: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    total_prompt_tokens: int = Field(default=0, ge=0)
    total_completion_tokens: int = Field(default=0, ge=0)
    total_cost_usd: float = Field(default=0.0, ge=0.0)
    total_wall_time_s: float = Field(default=0.0, ge=0.0)
    avg_latency_ms: float = Field(default=0.0, ge=0.0)
    results: List[SingleStepEvalResult] = Field(default_factory=list)


class SandboxConfig(BaseModel):
    """Runtime limits and Docker configuration for isolated task execution."""

    default_step_timeout_sec: int = Field(default=60, gt=0)
    default_task_timeout_sec: int = Field(default=300, gt=0)
    default_verifier_timeout_sec: int = Field(default=180, gt=0)
    default_build_timeout_sec: int = Field(default=600, gt=0)
    max_output_chars: int = Field(default=4000, ge=100)
    default_memory_mb: int = Field(default=2048, gt=0)
    default_cpus: float = Field(default=1.0, gt=0)
    network_mode: str = "bridge"
    pids_limit: Optional[int] = Field(default=256, gt=0)
    image_prefix: str = "tb-eval"
    prefer_prebuilt_image: bool = False


class ModelConfig(BaseModel):
    """Configuration for an OpenAI-compatible LLM endpoint and pricing."""

    name: str
    model_id: str
    base_url: Optional[str] = None
    api_key_env: str = "OPENAI_API_KEY"
    base_url_env: Optional[str] = "OPENAI_BASE_URL"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(default=None, gt=0)
    timeout_sec: float = Field(default=120.0, gt=0.0)
    max_retries: int = Field(default=5, ge=0)
    input_cost_per_1m_usd: float = Field(default=0.0, ge=0.0)
    cached_input_cost_per_1m_usd: Optional[float] = Field(default=None, ge=0.0)
    output_cost_per_1m_usd: float = Field(default=0.0, ge=0.0)


class ToolCallPayload(BaseModel):
    """Normalized function tool call returned by an OpenAI-compatible model."""

    id: str
    name: str
    arguments_raw: str


class LLMResponse(BaseModel):
    """Structured response from `OpenAICompatibleClient.chat_completion`."""

    content: Optional[str] = None
    reasoning_content: Optional[str] = None
    tool_calls: List[ToolCallPayload] = Field(default_factory=list)
    prompt_tokens: int = Field(default=0, ge=0)
    cached_prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    finish_reason: Optional[str] = None
    raw_model: Optional[str] = None


class RunConfigSnapshot(BaseModel):
    """Immutable experiment fingerprint stored in `runs/<run_id>/config_snapshot.json`."""

    run_id: str
    created_at: str
    agent_name: str
    scaffold_version: str
    model_name: str
    model_id: str
    base_url: Optional[str] = None
    temperature: float
    system_prompt: str
    prompt_hash: str
    max_steps: int = Field(gt=0)
    num_trials: int = Field(gt=0)
    concurrency: int = Field(gt=0)
    tasks_dir: str
    task_ids: List[str] = Field(default_factory=list)
    sandbox_config: SandboxConfig
    git_commit: str = "unknown"
    git_dirty: Optional[bool] = None


class CommandResult(BaseModel):
    """Structured result of running a single command inside a sandbox container."""

    exit_code: int
    stdout: str = ""
    stderr: str = ""
    combined_output: str = ""
    timed_out: bool = False
    truncated: bool = False
    duration_ms: float = Field(default=0.0, ge=0.0)


class OracleTaskResult(BaseModel):
    """Result of executing a task's Oracle reference solution and verifier."""

    task_id: str
    format_version: Literal["harbor", "legacy_v1"] = "harbor"
    passed: bool
    solution_exit_code: Optional[int] = None
    solution_timed_out: bool = False
    solution_output: str = ""
    outcome: Optional[OutcomeRecord] = None
    build_time_s: float = Field(default=0.0, ge=0.0)
    solution_time_s: float = Field(default=0.0, ge=0.0)
    verify_time_s: float = Field(default=0.0, ge=0.0)
    total_time_s: float = Field(default=0.0, ge=0.0)
    error: Optional[str] = None


class OracleRunReport(BaseModel):
    """Aggregate report returned by the `tb-eval oracle` sanity check."""

    tasks_dir: str
    total_tasks: int = Field(ge=0)
    passed_tasks: int = Field(ge=0)
    failed_tasks: int = Field(ge=0)
    error_tasks: int = Field(ge=0)
    pass_rate: float = Field(ge=0.0, le=1.0)
    results: List[OracleTaskResult] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Milestone 3: Stage 2 (Parsing), Stage 3 (Attribution), Calibration, Reports
# ---------------------------------------------------------------------------


class FailureCategory(str, Enum):
    """Controlled failure taxonomy for two-level error attribution and clustering."""

    INFRA_ERROR = "infra_error"
    FORMAT_OR_PARSE_ERROR = "format_or_parse_error"
    INFINITE_LOOP = "infinite_loop"
    BUDGET_EXHAUSTED = "budget_exhausted"
    MISUNDERSTOOD_SPEC = "misunderstood_spec"
    PREMATURE_TERMINATION = "premature_termination"
    WRONG_DIAGNOSIS = "wrong_diagnosis"
    PARTIAL_FIX = "partial_fix"
    TOOL_OR_ENV_MISUSE = "tool_or_env_misuse"
    POSSIBLE_TEST_FLAW = "possible_test_flaw"
    OTHER = "other"


PROCESS_RUBRIC_KEYS: tuple[str, ...] = (
    "inspected_before_edit",
    "verified_before_finish",
    "no_blind_retries",
    "minimal_redundancy",
)


class ParsedTraceMetrics(BaseModel):
    """Stage 2 zero-LLM deterministic trajectory features."""

    run_id: str
    task_id: str
    trial_idx: int = Field(default=0, ge=0)
    resolved: bool
    termination_reason: str
    total_steps: int = Field(ge=0)
    phase_counts: Dict[str, int] = Field(default_factory=dict)
    step_phases: List[Dict[str, Any]] = Field(default_factory=list)
    did_verify_before_finish: bool = False
    inspected_before_edit: bool = True
    error_step_count: int = Field(default=0, ge=0)
    error_step_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    parse_error_count: int = Field(default=0, ge=0)
    timeout_step_count: int = Field(default=0, ge=0)
    loop_detected: bool = False
    loop_start_step: Optional[int] = None
    first_error_step_heuristic: Optional[int] = None
    redundant_step_count: int = Field(default=0, ge=0)


class AttributionRecord(BaseModel):
    """Stage 3 two-level error attribution and boolean-rubric process evaluation."""

    run_id: str
    task_id: str
    trial_idx: int = Field(default=0, ge=0)
    resolved: bool
    attribution_level: Literal["rule", "llm", "passed"]
    rule_category: Optional[FailureCategory] = None
    final_category: Optional[FailureCategory] = None
    decisive_error_step: Optional[int] = None
    attribution_mode: Literal["rule", "all_at_once", "binary_search"] = "rule"
    root_cause_summary: str = ""
    evidence_quote: str = ""
    process_checks: Dict[str, bool] = Field(default_factory=dict)
    process_score: float = Field(default=0.0, ge=0.0, le=1.0)
    judge_model: Optional[str] = None
    judge_prompt_tokens: int = Field(default=0, ge=0)
    judge_completion_tokens: int = Field(default=0, ge=0)
    judge_cost_usd: float = Field(default=0.0, ge=0.0)
    judge_latency_ms: float = Field(default=0.0, ge=0.0)
    binary_search_rounds: int = Field(default=0, ge=0)


class HumanCalibrationItem(BaseModel):
    """Single item exported for human annotation and LLM-judge calibration."""

    item_id: str
    run_id: str
    task_id: str
    trial_idx: int = Field(default=0, ge=0)
    resolved: bool
    termination_reason: str
    instruction_summary: str
    key_steps_summary: List[str] = Field(default_factory=list)
    verifier_tail: str = ""
    blinded: bool = False
    judge_category: Optional[str] = None
    judge_decisive_step: Optional[int] = None
    judge_root_cause: Optional[str] = None
    judge_process_checks: Optional[Dict[str, bool]] = None
    human_category: Optional[str] = None
    human_decisive_step: Optional[int] = None
    human_notes: str = ""


class CalibrationReport(BaseModel):
    """Agreement and error-localization metrics comparing human labels vs. LLM judge."""

    total_items: int = Field(ge=0)
    annotated_items: int = Field(ge=0)
    exact_category_agreement: float = Field(ge=0.0, le=1.0)
    cohens_kappa: Optional[float] = None
    confusion_matrix: Dict[str, Dict[str, int]] = Field(default_factory=dict)
    step_annotated_items: int = Field(default=0, ge=0)
    step_exact_accuracy: Optional[float] = None
    step_within_1_accuracy: Optional[float] = None
    avg_judge_cost_usd: Optional[float] = None
    avg_judge_tokens: Optional[float] = None
    avg_binary_search_rounds: Optional[float] = None
    avg_judge_latency_ms: Optional[float] = None
    disagreements: List[Dict[str, Any]] = Field(default_factory=list)


class RunSummaryMetrics(BaseModel):
    """Stage 4-A aggregated multi-dimensional metrics for a single evaluation run."""

    run_id: str
    agent_name: str = "unknown"
    scaffold_version: str = "unknown"
    model_name: str = "unknown"
    model_id: str = "unknown"
    prompt_hash: str = ""
    git_commit: str = "unknown"
    max_steps: Optional[int] = None
    num_trials_configured: Optional[int] = None

    # Outcome & reliability
    total_trials: int = Field(ge=0)
    unique_tasks: int = Field(ge=0)
    resolved_trials: int = Field(ge=0)
    infra_error_trials: int = Field(default=0, ge=0)
    resolved_rate: float = Field(ge=0.0, le=1.0)
    effective_resolved_rate: float = Field(ge=0.0, le=1.0)
    pass_pow_k: Dict[int, float] = Field(default_factory=dict)
    pass_at_k: Dict[int, float] = Field(default_factory=dict)

    # Process & efficiency
    avg_steps: float = Field(default=0.0, ge=0.0)
    median_steps: float = Field(default=0.0, ge=0.0)
    avg_error_step_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    total_parse_errors: int = Field(default=0, ge=0)
    verify_before_finish_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    loop_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    avg_process_score: float = Field(default=0.0, ge=0.0, le=1.0)
    avg_process_score_passed: Optional[float] = None
    avg_process_score_failed: Optional[float] = None
    termination_counts: Dict[str, int] = Field(default_factory=dict)

    # Cost & latency
    total_prompt_tokens: int = Field(default=0, ge=0)
    total_completion_tokens: int = Field(default=0, ge=0)
    total_cost_usd: float = Field(default=0.0, ge=0.0)
    avg_cost_per_trial_usd: float = Field(default=0.0, ge=0.0)
    cost_per_resolved_usd: Optional[float] = None
    total_judge_cost_usd: float = Field(default=0.0, ge=0.0)
    avg_wall_time_s: float = Field(default=0.0, ge=0.0)

    # Failure distribution
    failure_category_counts: Dict[str, int] = Field(default_factory=dict)


class RunPairwiseDiff(BaseModel):
    """Task-level transitions between a baseline run and a candidate run."""

    baseline_run_id: str
    candidate_run_id: str
    common_tasks: int = Field(ge=0)
    improvements: List[str] = Field(default_factory=list)  # FAIL -> PASS
    regressions: List[str] = Field(default_factory=list)   # PASS -> FAIL
    both_pass: List[str] = Field(default_factory=list)
    both_fail: List[str] = Field(default_factory=list)
    delta_resolved_rate: float = 0.0
    delta_avg_steps: float = 0.0
    delta_avg_cost_usd: float = 0.0


class RunComparisonReport(BaseModel):
    """Multi-run ablation comparison summary and task-level diffs."""

    run_ids: List[str]
    summaries: List[RunSummaryMetrics]
    pairwise_diffs: List[RunPairwiseDiff] = Field(default_factory=list)

