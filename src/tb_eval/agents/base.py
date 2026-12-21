"""Abstract Agent interfaces decoupling EvalHarness from agent implementations."""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Tuple

from tb_eval.schemas import TaskSpec, TrialTrace


def compute_prompt_hash(prompt_text: str) -> str:
    """Compute a deterministic SHA-256 fingerprint of a system prompt."""
    return hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()


class BaseStepAgent(ABC):
    """Controlled single-step whitebox interface.

    The evaluation harness owns the execution loop, container isolation, step/time cutoffs,
    and tracing. This interface also natively supports container-free Single-Step regression
    evaluation in Milestone 4 by feeding truncated `messages` directly into `act()`.
    """

    name: str
    scaffold_version: str

    @property
    @abstractmethod
    def system_prompt(self) -> str:
        """System prompt used to initialize the conversation."""
        raise NotImplementedError

    @property
    def prompt_hash(self) -> str:
        """SHA-256 hash of `system_prompt` for experiment fingerprinting."""
        return compute_prompt_hash(self.system_prompt)

    @property
    @abstractmethod
    def tools(self) -> List[Dict[str, Any]]:
        """OpenAI Function Calling tool schemas exposed by this agent."""
        raise NotImplementedError

    @abstractmethod
    def act(
        self, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Decide the next single action given full conversation history.

        Returns `(action_dict, token_usage)`:
        - `action_dict`: {
            "thought": Optional[str],
            "tool_name": str,
            "tool_args": Dict[str, Any],
            "parse_error": Optional[str],
            "tool_call_id": Optional[str],
            "raw_tool_args": Optional[str],
            "assistant_message": Dict[str, Any],
          }
        - `token_usage`: {
            "prompt_tokens": int,
            "completion_tokens": int,
            "latency_ms": float,
            "estimated_cost_usd": float,
          }
        """
        raise NotImplementedError


class BaseExternalAgent(ABC):
    """Managed whole-task interface for wrapping external open-source agents.

    Adapters (e.g., mini-swe-agent, Terminus) execute inside an isolated `SandboxSession`
    (which exposes both `.exec_command(...)` and raw `.container`) and normalize native logs
    into the unified `TrialTrace` schema. `EvalEngine` remains solely responsible for container
    isolation, post-execution `tests/` injection, deterministic verification, and cleanup.
    """

    name: str
    scaffold_version: str = "external"

    @property
    def system_prompt(self) -> str:
        """System prompt used by the external agent (empty string if opaque)."""
        return ""

    @property
    def prompt_hash(self) -> str:
        """Deterministic SHA-256 fingerprint for RunConfigSnapshot."""
        fingerprint = self.system_prompt or f"external:{self.name}:{self.scaffold_version}"
        return compute_prompt_hash(fingerprint)

    @abstractmethod
    def run_task(self, task: TaskSpec, container: Any, max_steps: int) -> TrialTrace:
        """Run an external agent against an isolated container and return a standard TrialTrace."""
        raise NotImplementedError
