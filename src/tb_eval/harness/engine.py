"""Concurrent evaluation engine with checkpoint resume, budget cutoffs, and isolation."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple, Union

from tb_eval.agents.base import BaseExternalAgent, BaseStepAgent
from tb_eval.harness.trace_store import TraceStore, get_git_fingerprint, utc_now_iso
from tb_eval.sandbox.docker_runner import DockerSandboxRunner
from tb_eval.sandbox.verifier import BaseVerifier, DeterministicContainerVerifier
from tb_eval.schemas import (
    ModelConfig,
    OutcomeRecord,
    RunConfigSnapshot,
    StepRecord,
    TaskSpec,
    TrialTrace,
)

TerminationReason = Literal[
    "agent_finish", "max_steps", "timeout", "infra_error", "oracle_done"
]
AgentLike = Union[BaseStepAgent, BaseExternalAgent]


class EvalEngine:
    """Executes whitebox step agents and external adapters across Terminal-Bench tasks with strict isolation."""

    def __init__(
        self,
        sandbox_runner: DockerSandboxRunner,
        verifier: Optional[BaseVerifier] = None,
    ) -> None:
        self.sandbox_runner = sandbox_runner
        self.verifier: BaseVerifier = verifier or DeterministicContainerVerifier()

        # Per-task build synchronization so concurrent trials of the same task build once.
        self._build_guard = threading.Lock()
        self._task_build_locks: Dict[str, threading.Lock] = {}
        self._built_images: Dict[str, str] = {}

    def run(
        self,
        *,
        tasks: Sequence[TaskSpec],
        agent: AgentLike,
        model_config: ModelConfig,
        trace_store: TraceStore,
        max_steps: int = 30,
        num_trials: int = 1,
        concurrency: int = 1,
        resume: bool = False,
        tasks_dir: str = "",
        nocache: bool = False,
        on_trial_complete: Optional[Callable[[TrialTrace, int, int], None]] = None,
    ) -> List[TrialTrace]:
        """Run all `(task, trial_idx)` pairs, persisting each TrialTrace incrementally."""
        if max_steps <= 0:
            raise ValueError(f"max_steps must be > 0, got {max_steps}")
        if num_trials <= 0:
            raise ValueError(f"num_trials must be > 0, got {num_trials}")
        if concurrency <= 0:
            raise ValueError(f"concurrency must be > 0, got {concurrency}")

        if not resume and trace_store.has_existing_traces():
            raise ValueError(
                f"Run '{trace_store.run_id}' already has traces at {trace_store.traces_path}. "
                "Pass --resume to continue it or specify a new --run-id."
            )

        git_commit, git_dirty = get_git_fingerprint()
        snapshot = RunConfigSnapshot(
            run_id=trace_store.run_id,
            created_at=utc_now_iso(),
            agent_name=agent.name,
            scaffold_version=agent.scaffold_version,
            model_name=model_config.name,
            model_id=model_config.model_id,
            base_url=model_config.base_url,
            temperature=model_config.temperature,
            system_prompt=agent.system_prompt,
            prompt_hash=agent.prompt_hash,
            max_steps=max_steps,
            num_trials=num_trials,
            concurrency=concurrency,
            tasks_dir=tasks_dir,
            task_ids=[t.task_id for t in tasks],
            sandbox_config=self.sandbox_runner.config,
            git_commit=git_commit,
            git_dirty=git_dirty,
        )
        trace_store.write_config_snapshot(snapshot, overwrite=not resume)

        completed = trace_store.completed_keys() if resume else set()
        all_work: List[Tuple[TaskSpec, int]] = [
            (task, trial_idx)
            for task in tasks
            for trial_idx in range(num_trials)
        ]
        pending_work = [
            (task, trial_idx)
            for (task, trial_idx) in all_work
            if (task.task_id, trial_idx) not in completed
        ]

        total_trials = len(all_work)
        done_counter = len(all_work) - len(pending_work)
        progress_lock = threading.Lock()

        def _execute_item(task: TaskSpec, trial_idx: int) -> TrialTrace:
            trace = self.run_single_trial(
                task=task,
                trial_idx=trial_idx,
                run_id=trace_store.run_id,
                agent=agent,
                model_name=model_config.name,
                max_steps=max_steps,
                nocache=nocache,
            )
            trace_store.append_trace(trace)
            if on_trial_complete is not None:
                with progress_lock:
                    nonlocal done_counter
                    done_counter += 1
                    on_trial_complete(trace, done_counter, total_trials)
            return trace

        if concurrency == 1 or len(pending_work) <= 1:
            for task, trial_idx in pending_work:
                _execute_item(task, trial_idx)
        else:
            with ThreadPoolExecutor(max_workers=min(concurrency, len(pending_work))) as pool:
                futures = [
                    pool.submit(_execute_item, task, trial_idx)
                    for task, trial_idx in pending_work
                ]
                for fut in as_completed(futures):
                    fut.result()

        traces = trace_store.load_traces(skip_corrupted=True)
        traces.sort(key=lambda t: (t.task_id, t.trial_idx))
        return traces

    def run_single_trial(
        self,
        *,
        task: TaskSpec,
        trial_idx: int,
        run_id: str,
        agent: AgentLike,
        model_name: str,
        max_steps: int,
        nocache: bool = False,
    ) -> TrialTrace:
        """Execute one isolated trial of `agent` (whitebox or external) and verify final container state."""
        if isinstance(agent, BaseExternalAgent):
            return self._run_external_trial(
                task=task,
                trial_idx=trial_idx,
                run_id=run_id,
                agent=agent,
                model_name=model_name,
                max_steps=max_steps,
                nocache=nocache,
            )

        trial_start = time.monotonic()
        steps: List[StepRecord] = []
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": agent.system_prompt},
            {"role": "user", "content": task.instruction},
        ]
        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_cost_usd = 0.0

        try:
            image_tag = self._ensure_task_image(task, nocache=nocache)
        except Exception as exc:
            return self._build_infra_error_trace(
                run_id=run_id,
                task=task,
                trial_idx=trial_idx,
                agent=agent,
                model_name=model_name,
                messages=messages,
                steps=steps,
                total_prompt_tokens=total_prompt_tokens,
                total_completion_tokens=total_completion_tokens,
                total_cost_usd=total_cost_usd,
                wall_time_s=round(time.monotonic() - trial_start, 3),
                error_msg=f"Sandbox image build failed: {exc}",
            )

        try:
            with self.sandbox_runner.start_session(
                task, image_tag, enforce_isolation=True
            ) as session:
                termination_reason: Optional[TerminationReason] = None
                infra_error_msg: Optional[str] = None

                for step_idx in range(1, max_steps + 1):
                    elapsed = time.monotonic() - trial_start
                    if elapsed >= task.timeout_sec:
                        termination_reason = "timeout"
                        break

                    try:
                        action, usage = agent.act(messages, agent.tools)
                    except Exception as exc:
                        termination_reason = "infra_error"
                        infra_error_msg = f"Agent/LLM call failed at step {step_idx}: {exc}"
                        break

                    prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
                    completion_tokens = int(usage.get("completion_tokens", 0) or 0)
                    latency_ms = float(usage.get("latency_ms", 0.0) or 0.0)
                    step_cost = float(usage.get("estimated_cost_usd", 0.0) or 0.0)

                    total_prompt_tokens += prompt_tokens
                    total_completion_tokens += completion_tokens
                    total_cost_usd += step_cost

                    thought = action.get("thought")
                    tool_name = str(action.get("tool_name") or "")
                    tool_args = dict(action.get("tool_args") or {})
                    parse_error = action.get("parse_error")
                    tool_call_id = action.get("tool_call_id")
                    raw_tool_args = action.get("raw_tool_args")
                    extra_ignored = int(action.get("extra_tool_calls_ignored", 0) or 0)
                    assistant_message = action.get("assistant_message")

                    if isinstance(assistant_message, dict):
                        messages.append(assistant_message)

                    # Case 1: Model emitted no tool call or malformed tool JSON/args.
                    if parse_error:
                        feedback = (
                            f"Error: {parse_error} "
                            "Please fix your tool call and try again."
                        )
                        if tool_call_id:
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": tool_call_id,
                                    "content": feedback,
                                }
                            )
                        else:
                            messages.append({"role": "user", "content": feedback})

                        steps.append(
                            StepRecord(
                                step_idx=step_idx,
                                thought=thought,
                                tool_name=tool_name,
                                tool_args=tool_args,
                                observation=feedback,
                                exit_code=None,
                                parse_error=str(parse_error),
                                prompt_tokens=prompt_tokens,
                                completion_tokens=completion_tokens,
                                latency_ms=latency_ms,
                                tool_call_id=tool_call_id,
                                raw_tool_args=raw_tool_args,
                                cost_usd=step_cost,
                            )
                        )
                        continue

                    # Case 2: Agent explicitly called `finish`.
                    if tool_name == "finish":
                        ack = "Task finish acknowledged."
                        if tool_call_id:
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": tool_call_id,
                                    "content": ack,
                                }
                            )
                        steps.append(
                            StepRecord(
                                step_idx=step_idx,
                                thought=thought,
                                tool_name="finish",
                                tool_args=tool_args,
                                observation=ack,
                                exit_code=0,
                                parse_error=None,
                                prompt_tokens=prompt_tokens,
                                completion_tokens=completion_tokens,
                                latency_ms=latency_ms,
                                tool_call_id=tool_call_id,
                                raw_tool_args=raw_tool_args,
                                cost_usd=step_cost,
                            )
                        )
                        termination_reason = "agent_finish"
                        break

                    # Case 3: Agent called `execute_bash`.
                    if tool_name == "execute_bash":
                        remaining_sec = max(
                            1, int(task.timeout_sec - (time.monotonic() - trial_start))
                        )
                        step_timeout = min(
                            self.sandbox_runner.config.default_step_timeout_sec,
                            remaining_sec,
                        )
                        cmd_res = session.exec_command(
                            tool_args["command"],
                            timeout_sec=step_timeout,
                            workdir=tool_args.get("workdir"),
                        )
                        body = cmd_res.combined_output if cmd_res.combined_output else "(no output)"
                        observation = f"Exit code: {cmd_res.exit_code}\n{body}"
                        if extra_ignored > 0:
                            observation += (
                                f"\n[Note: {extra_ignored} extra tool call(s) in the same turn "
                                "were ignored; invoke one tool per step.]"
                            )

                        if tool_call_id:
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": tool_call_id,
                                    "content": observation,
                                }
                            )
                        else:
                            messages.append({"role": "user", "content": observation})

                        steps.append(
                            StepRecord(
                                step_idx=step_idx,
                                thought=thought,
                                tool_name="execute_bash",
                                tool_args=tool_args,
                                observation=observation,
                                exit_code=cmd_res.exit_code,
                                parse_error=None,
                                prompt_tokens=prompt_tokens,
                                completion_tokens=completion_tokens,
                                latency_ms=latency_ms,
                                tool_call_id=tool_call_id,
                                raw_tool_args=raw_tool_args,
                                cost_usd=step_cost,
                            )
                        )

                        if (time.monotonic() - trial_start) >= task.timeout_sec:
                            termination_reason = "timeout"
                            break
                        continue

                    # Fallback guard for any unexpected tool name bypassing agent validation.
                    err_msg = f"Unsupported tool '{tool_name}'."
                    if tool_call_id:
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tool_call_id,
                                "content": f"Error: {err_msg}",
                            }
                        )
                    else:
                        messages.append({"role": "user", "content": f"Error: {err_msg}"})
                    steps.append(
                        StepRecord(
                            step_idx=step_idx,
                            thought=thought,
                            tool_name=tool_name,
                            tool_args=tool_args,
                            observation=f"Error: {err_msg}",
                            exit_code=None,
                            parse_error=err_msg,
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens,
                            latency_ms=latency_ms,
                            tool_call_id=tool_call_id,
                            raw_tool_args=raw_tool_args,
                            cost_usd=step_cost,
                        )
                    )

                if termination_reason is None:
                    termination_reason = "max_steps"

                # Strictly post-execution verification: tests/ are ONLY injected here.
                if termination_reason == "infra_error":
                    outcome = OutcomeRecord(
                        resolved=False,
                        verifier_exit_code=-1,
                        verifier_stdout="",
                        verifier_stderr=infra_error_msg or "Infrastructure error",
                        termination_reason="infra_error",
                        reward=0.0,
                    )
                else:
                    outcome = self.verifier.verify(
                        task,
                        session,
                        termination_reason=termination_reason,
                    )
        except Exception as exc:
            return self._build_infra_error_trace(
                run_id=run_id,
                task=task,
                trial_idx=trial_idx,
                agent=agent,
                model_name=model_name,
                messages=messages,
                steps=steps,
                total_prompt_tokens=total_prompt_tokens,
                total_completion_tokens=total_completion_tokens,
                total_cost_usd=total_cost_usd,
                wall_time_s=round(time.monotonic() - trial_start, 3),
                error_msg=f"Sandbox/verifier runtime error: {exc}",
            )

        return TrialTrace(
            run_id=run_id,
            task_id=task.task_id,
            trial_idx=trial_idx,
            agent_name=agent.name,
            scaffold_version=agent.scaffold_version,
            model_name=model_name,
            prompt_hash=agent.prompt_hash,
            outcome=outcome,
            steps=steps,
            total_prompt_tokens=total_prompt_tokens,
            total_completion_tokens=total_completion_tokens,
            estimated_cost_usd=round(total_cost_usd, 8),
            wall_time_s=round(time.monotonic() - trial_start, 3),
            instruction=task.instruction,
            messages=messages,
        )

    def _run_external_trial(
        self,
        *,
        task: TaskSpec,
        trial_idx: int,
        run_id: str,
        agent: BaseExternalAgent,
        model_name: str,
        max_steps: int,
        nocache: bool = False,
    ) -> TrialTrace:
        """Run a BaseExternalAgent inside an isolated SandboxSession and verify strictly post-execution."""
        trial_start = time.monotonic()

        try:
            image_tag = self._ensure_task_image(task, nocache=nocache)
        except Exception as exc:
            return self._build_infra_error_trace(
                run_id=run_id,
                task=task,
                trial_idx=trial_idx,
                agent=agent,
                model_name=model_name,
                messages=[],
                steps=[],
                total_prompt_tokens=0,
                total_completion_tokens=0,
                total_cost_usd=0.0,
                wall_time_s=round(time.monotonic() - trial_start, 3),
                error_msg=f"Sandbox image build failed: {exc}",
            )

        try:
            with self.sandbox_runner.start_session(
                task, image_tag, enforce_isolation=True
            ) as session:
                ext_trace = agent.run_task(task, session, max_steps)
                term_reason = ext_trace.outcome.termination_reason

                # Harness retains sole authority over isolated post-execution verification.
                if term_reason == "infra_error":
                    outcome = ext_trace.outcome
                else:
                    outcome = self.verifier.verify(
                        task,
                        session,
                        termination_reason=term_reason,
                    )
        except Exception as exc:
            return self._build_infra_error_trace(
                run_id=run_id,
                task=task,
                trial_idx=trial_idx,
                agent=agent,
                model_name=model_name,
                messages=[],
                steps=[],
                total_prompt_tokens=0,
                total_completion_tokens=0,
                total_cost_usd=0.0,
                wall_time_s=round(time.monotonic() - trial_start, 3),
                error_msg=f"External agent runtime/verifier error: {exc}",
            )

        return ext_trace.model_copy(
            update={
                "run_id": run_id,
                "task_id": task.task_id,
                "trial_idx": trial_idx,
                "agent_name": agent.name,
                "scaffold_version": agent.scaffold_version,
                "model_name": model_name,
                "prompt_hash": ext_trace.prompt_hash or agent.prompt_hash,
                "outcome": outcome,
                "wall_time_s": round(time.monotonic() - trial_start, 3),
                "instruction": ext_trace.instruction or task.instruction,
            }
        )

    def _ensure_task_image(self, task: TaskSpec, *, nocache: bool = False) -> str:
        with self._build_guard:
            if task.task_id in self._built_images:
                return self._built_images[task.task_id]
            task_lock = self._task_build_locks.setdefault(task.task_id, threading.Lock())

        with task_lock:
            with self._build_guard:
                if task.task_id in self._built_images:
                    return self._built_images[task.task_id]
            image_tag, _build_s = self.sandbox_runner.build_image(task, nocache=nocache)
            with self._build_guard:
                self._built_images[task.task_id] = image_tag
            return image_tag

    @staticmethod
    def _build_infra_error_trace(
        *,
        run_id: str,
        task: TaskSpec,
        trial_idx: int,
        agent: AgentLike,
        model_name: str,
        messages: List[Dict[str, Any]],
        steps: List[StepRecord],
        total_prompt_tokens: int,
        total_completion_tokens: int,
        total_cost_usd: float,
        wall_time_s: float,
        error_msg: str,
    ) -> TrialTrace:
        return TrialTrace(
            run_id=run_id,
            task_id=task.task_id,
            trial_idx=trial_idx,
            agent_name=agent.name,
            scaffold_version=agent.scaffold_version,
            model_name=model_name,
            prompt_hash=agent.prompt_hash,
            outcome=OutcomeRecord(
                resolved=False,
                verifier_exit_code=-1,
                verifier_stdout="",
                verifier_stderr=error_msg,
                termination_reason="infra_error",
                reward=0.0,
            ),
            steps=steps,
            total_prompt_tokens=total_prompt_tokens,
            total_completion_tokens=total_completion_tokens,
            estimated_cost_usd=round(total_cost_usd, 8),
            wall_time_s=wall_time_s,
            instruction=task.instruction,
            messages=messages,
        )
