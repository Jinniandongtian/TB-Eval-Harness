"""Minimal whitebox Bash Agent (Milestone 2: baseline scaffold_version='v1')."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from tb_eval.agents.base import BaseStepAgent
from tb_eval.agents.llm_client import OpenAICompatibleClient

NO_TOOL_CALL_SENTINEL = "__no_tool_call__"

SUPPORTED_SCAFFOLD_VERSIONS = ("v1",)

V1_SYSTEM_PROMPT = """You are a command-line engineering agent working inside an isolated Linux Docker container.
Your goal is to complete the user's task using the provided tools.

Rules:
- Use `execute_bash` to inspect the environment and perform actions needed to complete the task.
- Each `execute_bash` call runs in a fresh, stateless shell process. Directory changes (`cd`) and shell variables do not persist across calls. To run a command in a specific directory, either pass the `workdir` parameter or chain commands with `&&` (for example: `cd /app && ls -la`).
- Do not run interactive commands that block waiting for stdin (such as `vim`, `nano`, or `less`).
- When you have completed the task, call the `finish` tool with a concise summary of your changes."""

WHITEBOX_BASH_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "execute_bash",
            "description": (
                "Execute a bash command inside the container in a stateless shell process. "
                "Directory changes do not persist between calls; pass `workdir` or use `&&`."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The bash command string to execute.",
                    },
                    "workdir": {
                        "type": "string",
                        "description": "Optional working directory inside the container for this command.",
                    },
                },
                "required": ["command"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Signal that the task is complete and stop execution.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "A concise summary of what was done to complete the task.",
                    },
                },
                "required": ["summary"],
                "additionalProperties": False,
            },
        },
    },
]

_ALLOWED_TOOL_NAMES = {"execute_bash", "finish"}


class WhiteboxBashAgent(BaseStepAgent):
    """Minimal function-calling Bash agent for baseline evaluation and scaffold ablation.

    Milestone 2 intentionally keeps `v1` naive (no forced self-verification, loop breaking,
    or context compression) so Milestone 4 ablations (`v1 -> v2 -> v3`) measure real gains.
    """

    name = "whitebox_bash"

    def __init__(
        self,
        llm_client: OpenAICompatibleClient,
        *,
        scaffold_version: str = "v1",
    ) -> None:
        if scaffold_version not in SUPPORTED_SCAFFOLD_VERSIONS:
            raise ValueError(
                f"Unsupported scaffold_version '{scaffold_version}'. "
                f"Milestone 2 supports: {', '.join(SUPPORTED_SCAFFOLD_VERSIONS)}."
            )
        self.llm_client = llm_client
        self.scaffold_version = scaffold_version
        self._system_prompt = V1_SYSTEM_PROMPT

    @property
    def system_prompt(self) -> str:
        return self._system_prompt

    @property
    def tools(self) -> List[Dict[str, Any]]:
        return WHITEBOX_BASH_TOOLS

    def act(
        self, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Request one tool call from the LLM and gracefully capture parse/protocol errors."""
        active_tools = tools or self.tools
        resp = self.llm_client.chat_completion(
            messages,
            tools=active_tools,
            tool_choice="auto",
            parallel_tool_calls=False,
        )

        usage: Dict[str, Any] = {
            "prompt_tokens": resp.prompt_tokens,
            "completion_tokens": resp.completion_tokens,
            "latency_ms": resp.latency_ms,
            "estimated_cost_usd": resp.estimated_cost_usd,
        }
        thought = self._combine_thought(resp.reasoning_content, resp.content)

        # Case 1: Model emitted text without calling any tool.
        if not resp.tool_calls:
            no_tool_assistant_message: Dict[str, Any] = {
                "role": "assistant",
                "content": resp.content or "",
            }
            if resp.reasoning_content is not None:
                no_tool_assistant_message["reasoning_content"] = resp.reasoning_content
            action = {
                "thought": thought,
                "tool_name": NO_TOOL_CALL_SENTINEL,
                "tool_args": {},
                "parse_error": (
                    "Model returned a response without calling any tool. "
                    "Call `execute_bash` to run commands or `finish` when the task is complete."
                ),
                "tool_call_id": None,
                "raw_tool_args": None,
                "assistant_message": no_tool_assistant_message,
                "extra_tool_calls_ignored": 0,
            }
            return action, usage

        # Execute strictly one tool call per step; keep assistant_message consistent with
        # the single tool response that the harness will append next (prevents OpenAI 400).
        tc = resp.tool_calls[0]
        extra_ignored = max(0, len(resp.tool_calls) - 1)
        assistant_message: Dict[str, Any] = {
            "role": "assistant",
            "content": resp.content,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": tc.arguments_raw,
                    },
                }
            ],
        }
        # DeepSeek thinking mode requires echoing `reasoning_content` back in subsequent turns.
        if resp.reasoning_content is not None:
            assistant_message["reasoning_content"] = resp.reasoning_content

        parsed_args, parse_error = self._parse_and_validate_tool_call(
            tc.name, tc.arguments_raw
        )

        action = {
            "thought": thought,
            "tool_name": tc.name or NO_TOOL_CALL_SENTINEL,
            "tool_args": parsed_args,
            "parse_error": parse_error,
            "tool_call_id": tc.id,
            "raw_tool_args": tc.arguments_raw,
            "assistant_message": assistant_message,
            "extra_tool_calls_ignored": extra_ignored,
        }
        return action, usage

    @staticmethod
    def _combine_thought(
        reasoning_content: Optional[str], content: Optional[str]
    ) -> Optional[str]:
        parts = [p.strip() for p in (reasoning_content, content) if p and p.strip()]
        if not parts:
            return None
        return "\n".join(parts)

    @staticmethod
    def _parse_and_validate_tool_call(
        tool_name: str, arguments_raw: str
    ) -> Tuple[Dict[str, Any], Optional[str]]:
        if tool_name not in _ALLOWED_TOOL_NAMES:
            return (
                {},
                f"Unknown tool '{tool_name}'. Allowed tools: {', '.join(sorted(_ALLOWED_TOOL_NAMES))}.",
            )

        try:
            parsed = json.loads(arguments_raw)
        except json.JSONDecodeError as exc:
            return (
                {},
                f"Invalid JSON arguments for tool '{tool_name}': {exc}",
            )

        if not isinstance(parsed, dict):
            return (
                {},
                f"Arguments for tool '{tool_name}' must be a JSON object, got {type(parsed).__name__}.",
            )

        if tool_name == "execute_bash":
            command = parsed.get("command")
            if not isinstance(command, str) or not command.strip():
                return (
                    {},
                    "Invalid arguments for 'execute_bash': 'command' must be a non-empty string.",
                )
            workdir = parsed.get("workdir")
            if workdir is not None and not isinstance(workdir, str):
                return (
                    {},
                    "Invalid arguments for 'execute_bash': 'workdir' must be a string when provided.",
                )
            clean_args: Dict[str, Any] = {"command": command}
            if isinstance(workdir, str) and workdir.strip():
                clean_args["workdir"] = workdir.strip()
            return clean_args, None

        # tool_name == "finish"
        summary = parsed.get("summary")
        if not isinstance(summary, str):
            return (
                {},
                "Invalid arguments for 'finish': 'summary' must be a string.",
            )
        return {"summary": summary}, None
