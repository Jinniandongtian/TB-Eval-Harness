"""Deterministic post-execution container verifier with Phase 2 extension points."""

from __future__ import annotations

import json
import shlex
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Tuple

from tb_eval.sandbox.docker_runner import (
    CONTAINER_TESTS_DIR,
    CONTAINER_VERIFIER_LOG_DIR,
    SandboxSession,
)
from tb_eval.schemas import CommandResult, OutcomeRecord, TaskSpec

TerminationReason = Literal[
    "agent_finish", "max_steps", "timeout", "infra_error", "oracle_done"
]


class VerifierError(RuntimeError):
    """Raised when container verification cannot be executed due to invalid setup."""


class BaseVerifier(ABC):
    """Abstract verifier interface.

    Phase 1 provides `DeterministicContainerVerifier` (native Terminal-Bench pytest/test.sh).
    Phase 2 can subclass or wrap this interface for partial-credit graders, augmented unit tests,
    or composite outcome+process verifiers without modifying the execution engine.
    """

    @abstractmethod
    def verify(
        self,
        task: TaskSpec,
        session: SandboxSession,
        *,
        termination_reason: TerminationReason = "agent_finish",
    ) -> OutcomeRecord:
        """Inspect final container state after execution and return a structured OutcomeRecord."""
        raise NotImplementedError


class DeterministicContainerVerifier(BaseVerifier):
    """Injects `tests/` into the container ONLY after execution and runs deterministic checks.

    Supports both:
    - Harbor convention: `tests/test.sh` writing reward to `/logs/verifier/reward.txt` (or `.json`)
    - Legacy v1 / direct pytest convention: `run-tests.sh` or `pytest /tests/test_outputs.py` exit code
    """

    def __init__(self, *, max_output_chars: int = 16_000) -> None:
        self.max_output_chars = max_output_chars

    def verify(
        self,
        task: TaskSpec,
        session: SandboxSession,
        *,
        termination_reason: TerminationReason = "agent_finish",
    ) -> OutcomeRecord:
        tests_dir = Path(task.tests_dir).resolve()
        if not tests_dir.is_dir():
            raise VerifierError(f"[{task.task_id}] Tests directory not found: {tests_dir}")

        # 1. Inject tests directory strictly post-execution via Docker put_archive.
        session.inject_directory(tests_dir, CONTAINER_TESTS_DIR, make_scripts_executable=True)

        # 2. Prepare /logs/verifier (Harbor standard reward sink) with clean state.
        session.exec_command(
            f"mkdir -p {shlex.quote(CONTAINER_VERIFIER_LOG_DIR)} && "
            f"rm -f {shlex.quote(CONTAINER_VERIFIER_LOG_DIR + '/reward.txt')} "
            f"{shlex.quote(CONTAINER_VERIFIER_LOG_DIR + '/reward.json')}",
            timeout_sec=30,
            truncate=False,
        )

        # 3. Determine test command and inject legacy root `run-tests.sh` if needed.
        test_cmd = self._prepare_test_command(task, tests_dir, session)

        # 4. Run verifier inside the container with timeout enforcement and generous output cap
        # so downstream Stage 3 attribution retains full pytest tracebacks.
        cmd_result = session.exec_command(
            test_cmd,
            timeout_sec=task.verifier_timeout_sec,
            max_output_chars=self.max_output_chars,
            truncate=True,
            env={"TEST_DIR": CONTAINER_TESTS_DIR},
        )

        # 5. Resolve pass/fail prioritizing Harbor reward file, falling back to exit code.
        resolved, reward, reward_source = self._evaluate_outcome(session, cmd_result)

        details: Dict[str, Any] = {
            "reward_source": reward_source,
            "verifier_command": test_cmd,
            "verifier_timed_out": cmd_result.timed_out,
            "verifier_duration_ms": cmd_result.duration_ms,
        }

        return OutcomeRecord(
            resolved=resolved,
            verifier_exit_code=cmd_result.exit_code,
            verifier_stdout=cmd_result.stdout,
            verifier_stderr=cmd_result.stderr,
            termination_reason=termination_reason,
            reward=reward,
            verifier_details=details,
        )

    @staticmethod
    def _prepare_test_command(
        task: TaskSpec, tests_dir: Path, session: SandboxSession
    ) -> str:
        if task.test_script_path:
            script_path = Path(task.test_script_path).resolve()
            if not script_path.is_file():
                raise VerifierError(
                    f"[{task.task_id}] Configured test script not found: {script_path}"
                )
            try:
                rel = script_path.relative_to(tests_dir)
                container_script = f"{CONTAINER_TESTS_DIR}/{rel.as_posix()}"
            except ValueError:
                # Legacy v1 `run-tests.sh` sits at task root outside `tests/`.
                session.inject_file(
                    script_path,
                    CONTAINER_TESTS_DIR,
                    dest_filename=script_path.name,
                    make_executable=True,
                )
                container_script = f"{CONTAINER_TESTS_DIR}/{script_path.name}"
            quoted_script = shlex.quote(container_script)
            return (
                f"if command -v bash >/dev/null 2>&1; then "
                f"bash {quoted_script}; else sh {quoted_script}; fi"
            )

        test_outputs = tests_dir / "test_outputs.py"
        if test_outputs.is_file():
            return f"pytest {CONTAINER_TESTS_DIR}/test_outputs.py -rA"

        return f"pytest {CONTAINER_TESTS_DIR} -rA"

    @staticmethod
    def _evaluate_outcome(
        session: SandboxSession, cmd_result: CommandResult
    ) -> Tuple[bool, float, str]:
        """Parse Harbor `/logs/verifier/reward.{txt,json}` if present; else use exit code.

        Important: Many Harbor `test.sh` scripts write `0` to `/logs/verifier/reward.txt`
        and then exit 0. Reading the reward file prevents false positives on those tasks.
        """
        if cmd_result.timed_out:
            return False, 0.0, "timeout"

        reward_txt = session.read_file(f"{CONTAINER_VERIFIER_LOG_DIR}/reward.txt")
        if reward_txt is not None and reward_txt.strip():
            parsed = _parse_float(reward_txt.strip())
            if parsed is not None:
                return parsed >= 1.0, parsed, "reward.txt"

        reward_json = session.read_file(f"{CONTAINER_VERIFIER_LOG_DIR}/reward.json")
        if reward_json is not None and reward_json.strip():
            parsed = _parse_reward_json(reward_json)
            if parsed is not None:
                return parsed >= 1.0, parsed, "reward.json"

        resolved = cmd_result.exit_code == 0
        return resolved, (1.0 if resolved else 0.0), "exit_code"


def _parse_float(raw: str) -> Optional[float]:
    first_line = raw.splitlines()[0].strip()
    try:
        return float(first_line)
    except ValueError:
        return None


def _parse_reward_json(raw: str) -> Optional[float]:
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if isinstance(payload, (int, float)) and not isinstance(payload, bool):
        return float(payload)
    if isinstance(payload, dict):
        for key in ("reward", "score", "passed"):
            val = payload.get(key)
            if isinstance(val, bool):
                return 1.0 if val else 0.0
            if isinstance(val, (int, float)):
                return float(val)
    return None
