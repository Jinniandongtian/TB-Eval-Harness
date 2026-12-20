"""Stage 2: Zero-LLM deterministic trajectory parser, phase classifier, and loop detector."""

from __future__ import annotations

import difflib
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from tb_eval.harness.trace_store import TraceStore
from tb_eval.schemas import ParsedTraceMetrics, StepRecord, TrialTrace

# Strip benign fd-to-/dev/null or fd-to-fd redirections before checking file-write `>`.
_BENIGN_REDIRECT_RE = re.compile(
    r"(?:(?:\d+|&)?>>?\s*/dev/null|\d+>&\d+|&>&\d+)"
)

_EXPLORE_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:ls|ll|head|tail|grep|egrep|fgrep|rg|find|xxd|hexdump|od|strings|"
        r"file|stat|pwd|whoami|id|env|printenv|ps|which|whereis|wc|du|df|tree|"
        r"readlink|realpath|nm|objdump|readelf|lsof|ss|netstat)\b"
    ),
    # `cat` reading a file (not `cat > file` or `cat <<EOF`)
    re.compile(r"\bcat\s+(?![><])"),
    re.compile(r"\bsed\s+-n\b"),
    re.compile(r"\bawk\b"),
    re.compile(r"\bgit\s+(?:status|log|show|branch|rev-parse|ls-files|grep|blame)\b"),
    re.compile(r"\binspect\.getsource\b"),
    re.compile(r"\bopen\s*\([^)]*['\"]r[b]?['\"]"),
    re.compile(r"\.(?:read_text|read_bytes|read)\s*\("),
)

_EDIT_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsed\s+(?:-[a-zA-Z]*i|--in-place)\b"),
    re.compile(
        r"\b(?:tee|rm|mv|cp|mkdir|touch|chmod|chown|patch|truncate)\b"
    ),
    re.compile(
        r"\bgit\s+(?:add|commit|checkout|reset|revert|rebase|merge|apply|"
        r"filter-repo|filter-branch|rm|mv|cherry-pick)\b"
    ),
    re.compile(
        r"\b(?:pip|pip3|uv|apt|apt-get|apk|yum|dnf|brew)\s+(?:install|uninstall|remove)\b"
    ),
    re.compile(r"\bperl\s+[^\n]*-[a-zA-Z]*i"),
    # Shell output redirection `>` or `>>` (excluding `->`, `>=`, `=>`, `<`, `&`, fd redirects)
    re.compile(r"(?<![-=<>0-9&])>>?(?![=>&])\s*[^\s&|;]+"),
    # Python file-writing patterns
    re.compile(r"\bopen\s*\([^)]*['\"][wax+][^'\"]*['\"]"),
    re.compile(r"\.(?:write_text|write_bytes|write)\s*\("),
    re.compile(r"\bjson\.dump\s*\("),
    re.compile(r"\bshutil\.(?:copy|copy2|copytree|move|rmtree)\s*\("),
    re.compile(r"\bos\.(?:remove|unlink|rename|replace|makedirs)\s*\("),
    re.compile(r"\b(?:INSERT\s+INTO|UPDATE\s+\w+\s+SET|DELETE\s+FROM|CREATE\s+TABLE|ALTER\s+TABLE)\b", re.IGNORECASE),
)

_VERIFY_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\bpytest\b"),
    re.compile(r"\bunittest\b"),
    re.compile(r"\bpython3?\s+[^\n]*(?:test_?\w*|\w+_test)\.py\b"),
    re.compile(r"\b(?:go|cargo|npm|yarn|pnpm|make|ctest)\s+test\b"),
    re.compile(r"\b(?:diff|cmp)\b"),
    re.compile(r"\bgit\s+diff\b"),
    re.compile(r"\bassert\b"),
    re.compile(r"\b(?:curl|wget)\b"),
    re.compile(r"\bjson\.loads?\b"),
    re.compile(r"\bjson\.tool\b"),
    re.compile(r"\bjq\b"),
    re.compile(r"\b(?:mypy|ruff|flake8|py_compile)\b"),
    re.compile(r"\bbash\s+-n\b"),
    re.compile(r"\bsqlite3\b[^\n]*\bSELECT\b", re.IGNORECASE),
    re.compile(r"\bverify\b", re.IGNORECASE),
)

_HEREDOC_START_RE = re.compile(r"<<-?\s*['\"]?([A-Za-z_][A-Za-z0-9_]*)['\"]?")


def _strip_benign_redirects(text: str) -> str:
    return _BENIGN_REDIRECT_RE.sub(" ", text)


def _split_shell_segments(command: str) -> List[str]:
    """Split a compound shell command on top-level `&&`, `||`, `;`, or newlines.

    Preserves quoted strings and heredoc bodies intact so inline Python scripts
    are not torn apart into broken fragments.
    """
    segments: List[str] = []
    lines = command.splitlines()
    buf: List[str] = []
    heredoc_delim: Optional[str] = None

    def _flush_logical_block(block: str) -> None:
        cur: List[str] = []
        in_single = False
        in_double = False
        escaped = False
        i = 0
        n = len(block)
        while i < n:
            ch = block[i]
            if escaped:
                cur.append(ch)
                escaped = False
                i += 1
                continue
            if ch == "\\" and not in_single:
                cur.append(ch)
                escaped = True
                i += 1
                continue
            if ch == "'" and not in_double:
                in_single = not in_single
                cur.append(ch)
                i += 1
                continue
            if ch == '"' and not in_single:
                in_double = not in_double
                cur.append(ch)
                i += 1
                continue

            if not in_single and not in_double:
                if block[i : i + 2] in ("&&", "||"):
                    seg = "".join(cur).strip()
                    if seg:
                        segments.append(seg)
                    cur = []
                    i += 2
                    continue
                if ch == ";":
                    seg = "".join(cur).strip()
                    if seg:
                        segments.append(seg)
                    cur = []
                    i += 1
                    continue
            cur.append(ch)
            i += 1
        tail = "".join(cur).strip()
        if tail:
            segments.append(tail)

    for line in lines:
        if heredoc_delim is not None:
            buf.append(line)
            if line.strip() == heredoc_delim:
                heredoc_delim = None
                _flush_logical_block("\n".join(buf))
                buf = []
            continue

        match = _HEREDOC_START_RE.search(line)
        if match:
            if buf:
                _flush_logical_block("\n".join(buf))
                buf = []
            heredoc_delim = match.group(1)
            buf.append(line)
        else:
            _flush_logical_block(line)

    if buf:
        _flush_logical_block("\n".join(buf))

    return segments or ([command.strip()] if command.strip() else [])


def _classify_segment(segment: str) -> Set[str]:
    cleaned = _strip_benign_redirects(segment)
    phases: Set[str] = set()

    if any(p.search(cleaned) for p in _EXPLORE_PATTERNS):
        phases.add("explore")
    if any(p.search(cleaned) for p in _EDIT_PATTERNS):
        phases.add("edit")
    if any(p.search(cleaned) for p in _VERIFY_PATTERNS):
        phases.add("verify")

    return phases


def _has_inline_verify_after_edit(segment: str) -> bool:
    """Check if a single inline script/segment runs a verify check after its last edit."""
    cleaned = _strip_benign_redirects(segment)
    edit_positions = [m.end() for p in _EDIT_PATTERNS for m in p.finditer(cleaned)]
    verify_positions = [m.start() for p in _VERIFY_PATTERNS for m in p.finditer(cleaned)]
    if not edit_positions or not verify_positions:
        return False
    return max(verify_positions) > max(edit_positions)


def classify_command_phases(command: str) -> Tuple[List[str], bool, bool]:
    """Classify a bash command into ordered phase tags.

    Returns `(phases, verified_after_edit_in_cmd, explored_before_edit_in_cmd)`.
    """
    segments = _split_shell_segments(command)
    if not segments:
        return ["other"], False, False

    all_phases: Set[str] = set()
    seg_phase_list: List[Set[str]] = []
    for seg in segments:
        seg_phases = _classify_segment(seg)
        seg_phase_list.append(seg_phases)
        all_phases.update(seg_phases)

    ordered = [p for p in ("explore", "edit", "verify") if p in all_phases]
    if not ordered:
        ordered = ["other"]

    edit_indices = [idx for idx, ps in enumerate(seg_phase_list) if "edit" in ps]
    verified_after_edit = False
    explored_before_edit = False

    if edit_indices:
        first_edit = edit_indices[0]
        last_edit = edit_indices[-1]
        if any("explore" in seg_phase_list[i] for i in range(first_edit)):
            explored_before_edit = True
        if any("verify" in seg_phase_list[i] for i in range(last_edit + 1, len(seg_phase_list))):
            verified_after_edit = True
        elif "verify" in seg_phase_list[last_edit] and _has_inline_verify_after_edit(
            segments[last_edit]
        ):
            verified_after_edit = True

    return ordered, verified_after_edit, explored_before_edit


def classify_step_phases(step: StepRecord) -> Tuple[List[str], bool, bool]:
    """Classify a single StepRecord into phase labels."""
    if step.parse_error:
        return ["parse_error"], False, False
    if step.tool_name == "finish":
        return ["finish"], False, False
    if step.tool_name == "execute_bash":
        cmd = str(step.tool_args.get("command", ""))
        return classify_command_phases(cmd)
    return ["other"], False, False


def _normalize_command(command: str) -> str:
    collapsed = re.sub(r"\s+", " ", command.strip()).lower()
    return collapsed


def _normalize_observation(observation: str) -> str:
    text = re.sub(r"^Exit code:\s*-?\d+\s*", "", observation.strip(), flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).lower()
    return text[:400]


def _similarity(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def detect_infinite_loop(
    steps: Sequence[StepRecord],
    *,
    window_size: int = 3,
    similarity_threshold: float = 0.85,
) -> Tuple[bool, Optional[int]]:
    """Detect sliding-window command repetition or identical repeated non-zero errors."""
    bash_steps = [
        s for s in steps if s.tool_name == "execute_bash" and not s.parse_error
    ]
    if len(bash_steps) < window_size:
        return False, None

    norm_cmds = [_normalize_command(str(s.tool_args.get("command", ""))) for s in bash_steps]
    norm_obs = [_normalize_observation(s.observation) for s in bash_steps]

    for i in range(len(bash_steps) - window_size + 1):
        window_steps = bash_steps[i : i + window_size]
        window_cmds = norm_cmds[i : i + window_size]
        window_obs = norm_obs[i : i + window_size]

        # Condition A: All consecutive commands in window have normalized similarity >= threshold.
        cmds_similar = all(
            _similarity(window_cmds[a], window_cmds[b]) >= similarity_threshold
            for a in range(window_size)
            for b in range(a + 1, window_size)
        )
        if cmds_similar and all(window_cmds):
            return True, window_steps[0].step_idx

        # Condition B: All steps in window share the same non-zero exit code and similar error output.
        exit_codes = [s.exit_code for s in window_steps]
        if (
            all(ec is not None and ec != 0 for ec in exit_codes)
            and len(set(exit_codes)) == 1
            and all(window_obs)
        ):
            obs_similar = all(
                _similarity(window_obs[a], window_obs[b]) >= similarity_threshold
                for a in range(window_size)
                for b in range(a + 1, window_size)
            )
            if obs_similar:
                return True, window_steps[0].step_idx

    return False, None


def parse_trace(trace: TrialTrace) -> ParsedTraceMetrics:
    """Extract deterministic Stage 2 trajectory metrics from a single TrialTrace."""
    phase_counts: Dict[str, int] = {
        "explore": 0,
        "edit": 0,
        "verify": 0,
        "finish": 0,
        "parse_error": 0,
        "other": 0,
    }
    step_phases_info: List[Dict[str, Any]] = []

    parse_error_count = 0
    error_step_count = 0
    timeout_step_count = 0
    redundant_step_count = 0

    first_edit_step: Optional[int] = None
    first_explore_step: Optional[int] = None
    first_edit_had_prior_explore_in_cmd = False

    last_edit_step: Optional[int] = None
    last_edit_had_tail_verify = False
    verify_steps_before_finish: List[int] = []

    first_error_candidates: List[int] = []

    prev_bash_norm_cmd: Optional[str] = None
    seen_explore_since_edit: Set[str] = set()

    for step in trace.steps:
        phases, verified_after_edit_in_cmd, explored_before_edit_in_cmd = classify_step_phases(step)
        for p in phases:
            phase_counts[p] = phase_counts.get(p, 0) + 1

        step_phases_info.append(
            {
                "step_idx": step.step_idx,
                "tool_name": step.tool_name,
                "phases": phases,
                "exit_code": step.exit_code,
                "parse_error": bool(step.parse_error),
            }
        )

        if step.parse_error:
            parse_error_count += 1
            error_step_count += 1
            redundant_step_count += 1
            first_error_candidates.append(step.step_idx)
            continue

        if step.tool_name == "finish":
            continue

        if step.tool_name == "execute_bash":
            is_err = step.exit_code is not None and step.exit_code != 0
            if is_err:
                error_step_count += 1
                first_error_candidates.append(step.step_idx)
            if step.exit_code == 124:
                timeout_step_count += 1

            norm_cmd = _normalize_command(str(step.tool_args.get("command", "")))
            if prev_bash_norm_cmd is not None and norm_cmd:
                if _similarity(prev_bash_norm_cmd, norm_cmd) >= 0.90:
                    redundant_step_count += 1
                elif (
                    phases == ["explore"]
                    and step.exit_code == 0
                    and norm_cmd in seen_explore_since_edit
                ):
                    redundant_step_count += 1

            if "edit" in phases:
                seen_explore_since_edit.clear()
                if first_edit_step is None:
                    first_edit_step = step.step_idx
                    first_edit_had_prior_explore_in_cmd = explored_before_edit_in_cmd
                last_edit_step = step.step_idx
                last_edit_had_tail_verify = verified_after_edit_in_cmd
            elif phases == ["explore"] and step.exit_code == 0 and norm_cmd:
                seen_explore_since_edit.add(norm_cmd)

            if "explore" in phases and first_explore_step is None:
                first_explore_step = step.step_idx

            if "verify" in phases:
                verify_steps_before_finish.append(step.step_idx)

            prev_bash_norm_cmd = norm_cmd

    loop_detected, loop_start_step = detect_infinite_loop(trace.steps)
    if loop_start_step is not None:
        first_error_candidates.append(loop_start_step)

    # Determine did_verify_before_finish:
    # True if there was a verify step strictly after the last edit (before finish),
    # OR the last edit step itself contained a verify check in its tail.
    if last_edit_step is None:
        did_verify_before_finish = False
    else:
        did_verify_before_finish = last_edit_had_tail_verify or any(
            v_idx > last_edit_step for v_idx in verify_steps_before_finish
        )

    # Determine inspected_before_edit:
    if first_edit_step is None:
        inspected_before_edit = True
    else:
        inspected_before_edit = first_edit_had_prior_explore_in_cmd or (
            first_explore_step is not None and first_explore_step < first_edit_step
        )

    total_steps = len(trace.steps)
    error_step_ratio = round(error_step_count / total_steps, 4) if total_steps > 0 else 0.0
    first_error_step = min(first_error_candidates) if first_error_candidates else None

    return ParsedTraceMetrics(
        run_id=trace.run_id,
        task_id=trace.task_id,
        trial_idx=trace.trial_idx,
        resolved=trace.outcome.resolved,
        termination_reason=trace.outcome.termination_reason,
        total_steps=total_steps,
        phase_counts=phase_counts,
        step_phases=step_phases_info,
        did_verify_before_finish=did_verify_before_finish,
        inspected_before_edit=inspected_before_edit,
        error_step_count=error_step_count,
        error_step_ratio=error_step_ratio,
        parse_error_count=parse_error_count,
        timeout_step_count=timeout_step_count,
        loop_detected=loop_detected,
        loop_start_step=loop_start_step,
        first_error_step_heuristic=first_error_step,
        redundant_step_count=redundant_step_count,
    )


def save_parsed_metrics(metrics: Sequence[ParsedTraceMetrics], output_path: str | Path) -> Path:
    """Atomically write `parsed_metrics.jsonl`."""
    path = Path(output_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".jsonl.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        for item in metrics:
            fh.write(item.model_dump_json() + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)
    return path


def load_parsed_metrics(path: str | Path) -> List[ParsedTraceMetrics]:
    """Read `parsed_metrics.jsonl` into a list of ParsedTraceMetrics."""
    file_path = Path(path).expanduser().resolve()
    if not file_path.is_file():
        return []
    records: List[ParsedTraceMetrics] = []
    with file_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                records.append(ParsedTraceMetrics.model_validate_json(stripped))
    return records


def parse_run(
    runs_dir: str | Path,
    run_id: str,
) -> Tuple[List[ParsedTraceMetrics], Path]:
    """Parse all traces in `runs/<run_id>/traces.jsonl` and write `parsed_metrics.jsonl`."""
    store = TraceStore(runs_dir=runs_dir, run_id=run_id)
    traces = store.load_traces(skip_corrupted=True)
    metrics = [parse_trace(t) for t in traces]
    out_path = save_parsed_metrics(metrics, store.run_dir / "parsed_metrics.jsonl")
    return metrics, out_path
