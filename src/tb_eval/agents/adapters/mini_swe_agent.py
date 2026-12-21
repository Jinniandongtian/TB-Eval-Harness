"""External open-source agent adapter for SWE-agent's `mini-swe-agent` paradigm."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

from tb_eval.agents.base import BaseExternalAgent
from tb_eval.agents.llm_client import OpenAICompatibleClient
from tb_eval.schemas import OutcomeRecord, StepRecord, TaskSpec, TrialTrace

COMPLETION_SENTINEL = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"

# Faithful reference prompt matching SWE-agent/mini-swe-agent's plain-text bash-block protocol
# (no OpenAI Function Calling tools; single fenced bash block per turn; sentinel completion).
MINI_SWE_SYSTEM_PROMPT = f"""You are a helpful assistant that can interact multiple times with a computer shell to solve programming and system engineering tasks.

Your response must contain exactly ONE bash code block with ONE command (or commands connected with && or ;).
Format every response as:

THOUGHT: brief explanation of what you are doing next.

```bash
your_command_here
```

Important rules:
- Each bash code block runs in a fresh, stateless shell process (directory changes do not persist; use `cd ... && ...`).
- Do not include more than one bash code block per response.
- Do not run interactive commands that wait for stdin (e.g. vim, nano, less).
- When you have completely finished the task and verified your solution, finish by running:
```bash
echo {COMPLETION_SENTINEL}
```"""

_BASH_BLOCK_RE = re.compile(r"```(?:bash|sh)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_ANY_CODE_BLOCK_RE = re.compile(r"```[a-zA-Z0-9_-]*\s*\n(.*?)```", re.DOTALL)


def extract_miniswe_bash_command(text: str) -> Tuple[Optional[str], Optional[str]]:
    """Extract the single fenced bash command block per mini-swe-agent protocol.

    Returns `(command, parse_error)`.
    """
    raw = text or ""
    matches = _BASH_BLOCK_RE.findall(raw)
    if len(matches) == 1:
        cmd = matches[0].strip()
        if not cmd:
            return None, "Empty bash code block."
        return cmd, None
    if len(matches) > 1:
        return (
            None,
            f"Found {len(matches)} bash code blocks; expected exactly 1 bash code block per turn.",
        )

    # Fallback check if model omitted `bash` language tag on a single code fence.
    generic = _ANY_CODE_BLOCK_RE.findall(raw)
    if len(generic) == 1:
        cmd = generic[0].strip()
        if cmd:
            return cmd, None

    return (
        None,
        "No valid ```bash ... ``` code block found in response. Emit exactly one bash block.",
    )


def _extract_thought_outside_block(text: str) -> Optional[str]:
    cleaned = _BASH_BLOCK_RE.sub("", text or "").strip()
    return cleaned if cleaned else None


def normalize_miniswe_trajectory(
    raw_traj: Dict[str, Any],
    *,
    task_id: str,
    run_id: str = "external_import",
    trial_idx: int = 0,
    model_name: str = "unknown",
    agent_name: str = "mini_swe_agent",
    scaffold_version: str = "external_traj",
    prompt_hash: str = "",
    instruction: str = "",
    outcome: Optional[OutcomeRecord] = None,
) -> TrialTrace:
    """Normalize an upstream `mini-swe-agent` `.traj.json` dict into our unified TrialTrace schema.

    Supports upstream `mini-swe-agent` format:
      {
        "messages": [{"role": "system"|"user"|"assistant", "content": "..."}],
        "info": {"exit_status": "...", "model_stats": {"instance_cost": ..., "api_calls": ...}}
      }
    """
    messages: List[Dict[str, Any]] = list(raw_traj.get("messages") or [])
    info: Dict[str, Any] = dict(raw_traj.get("info") or {})
    model_stats: Dict[str, Any] = dict(info.get("model_stats") or {})

    if not instruction:
        for msg in messages:
            if msg.get("role") == "user" and msg.get("content"):
                instruction = str(msg["content"])
                break

    steps: List[StepRecord] = []
    step_idx = 0
    for i, msg in enumerate(messages):
        if msg.get("role") != "assistant":
            continue
        step_idx += 1
        content = str(msg.get("content") or "")
        cmd, parse_err = extract_miniswe_bash_command(content)
        thought = _extract_thought_outside_block(content)

        # Next user message carries the shell observation in mini-swe-agent format.
        obs = ""
        if i + 1 < len(messages) and messages[i + 1].get("role") == "user":
            obs = str(messages[i + 1].get("content") or "")

        exit_code: Optional[int] = None
        rc_match = re.search(r"<returncode>\s*(-?\d+)\s*</returncode>", obs)
        if not rc_match:
            rc_match = re.search(r"Exit code:\s*(-?\d+)", obs, re.IGNORECASE)
        if rc_match:
            exit_code = int(rc_match.group(1))

        if parse_err is not None:
            steps.append(
                StepRecord(
                    step_idx=step_idx,
                    thought=thought,
                    tool_name="execute_bash",
                    tool_args={},
                    observation=obs,
                    exit_code=None,
                    parse_error=parse_err,
                )
            )
        else:
            assert cmd is not None
            is_sentinel = COMPLETION_SENTINEL in cmd
            steps.append(
                StepRecord(
                    step_idx=step_idx,
                    thought=thought,
                    tool_name="finish" if is_sentinel else "execute_bash",
                    tool_args={"summary": thought or COMPLETION_SENTINEL}
                    if is_sentinel
                    else {"command": cmd},
                    observation=obs,
                    exit_code=0 if is_sentinel and exit_code is None else exit_code,
                    parse_error=None,
                )
            )

    exit_status = str(info.get("exit_status") or "").lower()
    if "submitted" in exit_status or any(s.tool_name == "finish" for s in steps):
        term_reason: Literal[
            "agent_finish", "max_steps", "timeout", "infra_error", "oracle_done"
        ] = "agent_finish"
    elif "limit" in exit_status or "step" in exit_status:
        term_reason = "max_steps"
    elif "timeout" in exit_status:
        term_reason = "timeout"
    else:
        term_reason = "max_steps"

    resolved_outcome = outcome or OutcomeRecord(
        resolved=False,
        verifier_exit_code=-1,
        verifier_stdout="",
        termination_reason=term_reason,
    )

    return TrialTrace(
        run_id=run_id,
        task_id=task_id,
        trial_idx=trial_idx,
        agent_name=agent_name,
        scaffold_version=scaffold_version,
        model_name=model_name,
        prompt_hash=prompt_hash,
        outcome=resolved_outcome,
        steps=steps,
        total_prompt_tokens=int(model_stats.get("prompt_tokens", 0) or 0),
        total_completion_tokens=int(model_stats.get("completion_tokens", 0) or 0),
        estimated_cost_usd=float(model_stats.get("instance_cost", 0.0) or 0.0),
        wall_time_s=float(info.get("wall_time_s", 0.0) or 0.0),
        instruction=instruction,
        messages=messages,
    )


def load_miniswe_traj_file(
    traj_path: str | Path,
    *,
    task_id: str,
    run_id: str = "external_import",
    model_name: str = "unknown",
) -> TrialTrace:
    """Load an upstream `mini-swe-agent` `.traj.json` file and normalize to TrialTrace."""
    raw = json.loads(Path(traj_path).expanduser().resolve().read_text(encoding="utf-8"))
    return normalize_miniswe_trajectory(
        raw,
        task_id=task_id,
        run_id=run_id,
        model_name=model_name,
    )


class _SandboxSessionMiniEnv:
    """Thin environment bridge forwarding upstream `minisweagent` commands into our SandboxSession."""

    def __init__(self, session: Any, step_timeout_sec: int = 60) -> None:
        self._session = session
        self._step_timeout_sec = step_timeout_sec

    def execute(self, command: str, cwd: str = "", timeout: Optional[int] = None) -> Dict[str, Any]:
        res = self._session.exec_command(
            command,
            timeout_sec=timeout or self._step_timeout_sec,
            workdir=cwd or None,
        )
        return {
            "output": res.combined_output,
            "returncode": res.exit_code,
        }

    def get_template_vars(self) -> Dict[str, Any]:
        return {"system": "Linux", "release": "", "version": "", "machine": ""}


class MiniSweAgentAdapter(BaseExternalAgent):
    """External agent adapter implementing `BaseExternalAgent` for `mini-swe-agent`.

    Supports two backends:
    - `backend="protocol"` (default, zero extra dependencies): faithfully runs mini-swe-agent's
      plain-text Markdown ```bash ... ``` + `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` loop over
      our `OpenAICompatibleClient` and `SandboxSession`, normalizing into `TrialTrace`.
    - `backend="native"` / `"auto"`: delegates to upstream `minisweagent.agents.default.DefaultAgent`
      if the optional `mini-swe-agent` package is installed, bridged into our isolated `SandboxSession`.
    """

    name = "mini_swe_agent"

    def __init__(
        self,
        llm_client: OpenAICompatibleClient,
        *,
        backend: Literal["protocol", "native", "auto"] = "protocol",
        system_prompt: Optional[str] = None,
    ) -> None:
        self.llm_client = llm_client
        self.backend = backend
        self._system_prompt = system_prompt or MINI_SWE_SYSTEM_PROMPT
        self.scaffold_version = f"miniswe_{backend}"

    @property
    def system_prompt(self) -> str:
        return self._system_prompt

    def run_task(self, task: TaskSpec, container: Any, max_steps: int) -> TrialTrace:
        """Execute mini-swe-agent inside the isolated SandboxSession and return a normalized TrialTrace."""
        if self.backend in ("native", "auto") and self._native_available():
            return self._run_native(task, container, max_steps)
        if self.backend == "native":
            raise RuntimeError(
                "Requested mini_swe_agent backend='native', but package 'minisweagent' is not installed. "
                "Install it (`uv pip install mini-swe-agent`) or use backend='protocol' / 'auto'."
            )
        return self._run_protocol(task, container, max_steps)

    @staticmethod
    def _native_available() -> bool:
        try:
            import minisweagent  # type: ignore[import-not-found]  # noqa: F401

            return True
        except ImportError:
            return False

    def _run_native(self, task: TaskSpec, session: Any, max_steps: int) -> TrialTrace:
        """Delegate execution to installed upstream `minisweagent` bridged to our SandboxSession."""
        from minisweagent.agents.default import DefaultAgent  # type: ignore[import-not-found]

        start = time.monotonic()
        prompt_tokens_total = 0
        comp_tokens_total = 0
        cost_total = 0.0

        class _OpenAIClientBridge:
            def __init__(self, client: OpenAICompatibleClient) -> None:
                self._client = client
                self.cost = 0.0
                self.n_calls = 0

            def query(self, messages: List[Dict[str, Any]], **_kwargs: Any) -> Dict[str, Any]:
                nonlocal prompt_tokens_total, comp_tokens_total, cost_total
                resp = self._client.chat_completion(messages)
                prompt_tokens_total += resp.prompt_tokens
                comp_tokens_total += resp.completion_tokens
                cost_total += resp.estimated_cost_usd
                self.cost = cost_total
                self.n_calls += 1
                return {"content": resp.content or ""}

            def get_template_vars(self) -> Dict[str, Any]:
                return {"model_name": self._client.config.model_id}

        env_bridge = _SandboxSessionMiniEnv(
            session,
            step_timeout_sec=getattr(
                getattr(session, "config", None), "default_step_timeout_sec", 60
            ),
        )
        model_bridge = _OpenAIClientBridge(self.llm_client)
        native_agent = DefaultAgent(model_bridge, env_bridge, step_limit=max_steps)
        exit_status, _final_msg = native_agent.run(task.instruction)

        raw_traj = {
            "messages": list(getattr(native_agent, "messages", [])),
            "info": {
                "exit_status": str(exit_status),
                "wall_time_s": round(time.monotonic() - start, 3),
                "model_stats": {
                    "prompt_tokens": prompt_tokens_total,
                    "completion_tokens": comp_tokens_total,
                    "instance_cost": round(cost_total, 8),
                },
            },
        }
        return normalize_miniswe_trajectory(
            raw_traj,
            task_id=task.task_id,
            model_name=self.llm_client.config.name,
            agent_name=self.name,
            scaffold_version="miniswe_native",
            prompt_hash=self.prompt_hash,
            instruction=task.instruction,
        )

    def _run_protocol(self, task: TaskSpec, session: Any, max_steps: int) -> TrialTrace:
        """Run faithful mini-swe-agent plain-text bash-block loop inside `SandboxSession`."""
        start = time.monotonic()
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": task.instruction},
        ]
        steps: List[StepRecord] = []
        total_prompt = 0
        total_comp = 0
        total_cost = 0.0
        termination_reason: Optional[
            Literal["agent_finish", "max_steps", "timeout", "infra_error", "oracle_done"]
        ] = None
        infra_err: Optional[str] = None
        default_step_timeout = getattr(
            getattr(session, "config", None), "default_step_timeout_sec", 60
        )

        for step_idx in range(1, max_steps + 1):
            if (time.monotonic() - start) >= task.timeout_sec:
                termination_reason = "timeout"
                break

            try:
                # Notice: mini-swe-agent uses NO OpenAI Function Calling `tools` parameter.
                resp = self.llm_client.chat_completion(messages)
            except Exception as exc:
                termination_reason = "infra_error"
                infra_err = f"External agent LLM call failed at step {step_idx}: {exc}"
                break

            total_prompt += resp.prompt_tokens
            total_comp += resp.completion_tokens
            total_cost += resp.estimated_cost_usd

            content = resp.content or ""
            assistant_msg: Dict[str, Any] = {"role": "assistant", "content": content}
            if resp.reasoning_content is not None:
                assistant_msg["reasoning_content"] = resp.reasoning_content
            messages.append(assistant_msg)

            cmd, parse_err = extract_miniswe_bash_command(content)
            thought = _extract_thought_outside_block(content)
            if resp.reasoning_content and resp.reasoning_content.strip():
                thought = (
                    f"{resp.reasoning_content.strip()}\n{thought}".strip()
                    if thought
                    else resp.reasoning_content.strip()
                )

            if parse_err is not None or cmd is None:
                feedback = (
                    f"Format error: {parse_err} "
                    "Please respond with THOUGHT followed by exactly one ```bash ... ``` block."
                )
                messages.append({"role": "user", "content": feedback})
                steps.append(
                    StepRecord(
                        step_idx=step_idx,
                        thought=thought,
                        tool_name="execute_bash",
                        tool_args={},
                        observation=feedback,
                        exit_code=None,
                        parse_error=parse_err,
                        prompt_tokens=resp.prompt_tokens,
                        completion_tokens=resp.completion_tokens,
                        latency_ms=resp.latency_ms,
                        cost_usd=resp.estimated_cost_usd,
                    )
                )
                continue

            remaining_sec = max(1, int(task.timeout_sec - (time.monotonic() - start)))
            cmd_res = session.exec_command(
                cmd,
                timeout_sec=min(default_step_timeout, remaining_sec),
            )
            body = cmd_res.combined_output if cmd_res.combined_output else "(no output)"
            obs_msg = (
                f"<returncode>{cmd_res.exit_code}</returncode>\n"
                f"<output>\n{body}\n</output>"
            )
            messages.append({"role": "user", "content": obs_msg})

            # Detect mini-swe-agent's official completion sentinel in command output.
            first_line = (cmd_res.stdout or "").strip().splitlines()[0] if (cmd_res.stdout or "").strip() else ""
            completed = (
                cmd_res.exit_code == 0
                and (
                    first_line.strip() == COMPLETION_SENTINEL
                    or COMPLETION_SENTINEL in (cmd_res.stdout or "")
                )
            )

            steps.append(
                StepRecord(
                    step_idx=step_idx,
                    thought=thought,
                    tool_name="finish" if completed else "execute_bash",
                    tool_args={"summary": thought or COMPLETION_SENTINEL}
                    if completed
                    else {"command": cmd},
                    observation=f"Exit code: {cmd_res.exit_code}\n{body}",
                    exit_code=cmd_res.exit_code,
                    parse_error=None,
                    prompt_tokens=resp.prompt_tokens,
                    completion_tokens=resp.completion_tokens,
                    latency_ms=resp.latency_ms,
                    cost_usd=resp.estimated_cost_usd,
                )
            )

            if completed:
                termination_reason = "agent_finish"
                break

            if (time.monotonic() - start) >= task.timeout_sec:
                termination_reason = "timeout"
                break

        if termination_reason is None:
            termination_reason = "max_steps"

        return TrialTrace(
            run_id="pending",
            task_id=task.task_id,
            trial_idx=0,
            agent_name=self.name,
            scaffold_version=self.scaffold_version,
            model_name=self.llm_client.config.name,
            prompt_hash=self.prompt_hash,
            outcome=OutcomeRecord(
                resolved=False,
                verifier_exit_code=-1,
                verifier_stdout="",
                verifier_stderr=infra_err or "",
                termination_reason=termination_reason,
                reward=0.0,
            ),
            steps=steps,
            total_prompt_tokens=total_prompt,
            total_completion_tokens=total_comp,
            estimated_cost_usd=round(total_cost, 8),
            wall_time_s=round(time.monotonic() - start, 3),
            instruction=task.instruction,
            messages=messages,
        )
