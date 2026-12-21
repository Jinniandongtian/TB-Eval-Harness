"""Unit tests for WhiteboxBashAgent (v1 prompt, tool parsing, and error recovery)."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from tb_eval.agents.base import compute_prompt_hash
from tb_eval.agents.whitebox_bash import (
    NO_TOOL_CALL_SENTINEL,
    V1_SYSTEM_PROMPT,
    WHITEBOX_BASH_TOOLS,
    WhiteboxBashAgent,
)
from tb_eval.schemas import LLMResponse, ToolCallPayload


def _make_agent(response: LLMResponse) -> WhiteboxBashAgent:
    mock_llm = MagicMock()
    mock_llm.chat_completion.return_value = response
    return WhiteboxBashAgent(llm_client=mock_llm, scaffold_version="v1")


def test_v1_prompt_and_scaffold_guard() -> None:
    agent = _make_agent(LLMResponse())
    assert agent.name == "whitebox_bash"
    assert agent.scaffold_version == "v1"
    assert agent.system_prompt == V1_SYSTEM_PROMPT
    assert agent.prompt_hash == compute_prompt_hash(V1_SYSTEM_PROMPT)
    # Prompt explains stateless shell & workdir / && rule
    assert "workdir" in agent.system_prompt
    assert "&&" in agent.system_prompt

    tool_names = [t["function"]["name"] for t in agent.tools]
    assert tool_names == ["execute_bash", "finish"]

    with pytest.raises(ValueError, match="Unsupported scaffold_version"):
        WhiteboxBashAgent(llm_client=MagicMock(), scaffold_version="v2")


def test_act_parses_valid_execute_bash_and_finish() -> None:
    resp = LLMResponse(
        content="Inspecting directory",
        tool_calls=[
            ToolCallPayload(
                id="call_1",
                name="execute_bash",
                arguments_raw='{"command": "ls -la", "workdir": "/app"}',
            )
        ],
        prompt_tokens=100,
        completion_tokens=25,
        latency_ms=150.0,
        estimated_cost_usd=0.0005,
    )
    agent = _make_agent(resp)
    action, usage = agent.act([{"role": "user", "content": "check"}], WHITEBOX_BASH_TOOLS)

    assert action["parse_error"] is None
    assert action["thought"] == "Inspecting directory"
    assert action["tool_name"] == "execute_bash"
    assert action["tool_args"] == {"command": "ls -la", "workdir": "/app"}
    assert action["tool_call_id"] == "call_1"
    assert usage["prompt_tokens"] == 100
    assert usage["completion_tokens"] == 25
    assert usage["estimated_cost_usd"] == pytest.approx(0.0005)

    finish_resp = LLMResponse(
        tool_calls=[
            ToolCallPayload(
                id="call_2",
                name="finish",
                arguments_raw='{"summary": "Fixed config.json"}',
            )
        ]
    )
    finish_agent = _make_agent(finish_resp)
    f_action, _ = finish_agent.act([], WHITEBOX_BASH_TOOLS)
    assert f_action["parse_error"] is None
    assert f_action["tool_name"] == "finish"
    assert f_action["tool_args"] == {"summary": "Fixed config.json"}


def test_act_handles_malformed_json_without_crashing() -> None:
    resp = LLMResponse(
        content="Trying to edit",
        tool_calls=[
            ToolCallPayload(
                id="call_bad_json",
                name="execute_bash",
                arguments_raw='{"command": "echo hi"',  # Missing closing brace
            )
        ],
    )
    agent = _make_agent(resp)
    action, _ = agent.act([], WHITEBOX_BASH_TOOLS)

    assert action["tool_name"] == "execute_bash"
    assert action["tool_args"] == {}
    assert action["tool_call_id"] == "call_bad_json"
    assert action["raw_tool_args"] == '{"command": "echo hi"'
    assert action["parse_error"] is not None
    assert "Invalid JSON arguments" in action["parse_error"]


def test_act_handles_missing_required_arg_and_unknown_tool() -> None:
    missing_cmd = LLMResponse(
        tool_calls=[
            ToolCallPayload(
                id="call_missing",
                name="execute_bash",
                arguments_raw='{"workdir": "/app"}',
            )
        ]
    )
    action1, _ = _make_agent(missing_cmd).act([], WHITEBOX_BASH_TOOLS)
    assert action1["parse_error"] is not None
    assert "'command'" in action1["parse_error"]

    unknown_tool = LLMResponse(
        tool_calls=[
            ToolCallPayload(
                id="call_unknown",
                name="read_file",
                arguments_raw='{"path": "/app/config.json"}',
            )
        ]
    )
    action2, _ = _make_agent(unknown_tool).act([], WHITEBOX_BASH_TOOLS)
    assert action2["parse_error"] is not None
    assert "Unknown tool 'read_file'" in action2["parse_error"]


def test_act_handles_no_tool_call_text_response() -> None:
    resp = LLMResponse(content="I think the file is already fixed.")
    agent = _make_agent(resp)
    action, _ = agent.act([], WHITEBOX_BASH_TOOLS)

    assert action["tool_name"] == NO_TOOL_CALL_SENTINEL
    assert action["tool_call_id"] is None
    assert action["parse_error"] is not None
    assert "without calling any tool" in action["parse_error"]
    assert action["assistant_message"] == {
        "role": "assistant",
        "content": "I think the file is already fixed.",
    }


def test_act_trims_multiple_tool_calls_to_single_step() -> None:
    resp = LLMResponse(
        tool_calls=[
            ToolCallPayload(id="call_1", name="execute_bash", arguments_raw='{"command": "pwd"}'),
            ToolCallPayload(id="call_2", name="execute_bash", arguments_raw='{"command": "ls"}'),
        ]
    )
    action, _ = _make_agent(resp).act([], WHITEBOX_BASH_TOOLS)

    assert action["parse_error"] is None
    assert action["tool_call_id"] == "call_1"
    assert action["extra_tool_calls_ignored"] == 1
    assert len(action["assistant_message"]["tool_calls"]) == 1
    assert action["assistant_message"]["tool_calls"][0]["id"] == "call_1"
    assert "reasoning_content" not in action["assistant_message"]


def test_act_preserves_reasoning_content_on_assistant_message() -> None:
    # Tool-call response with thinking-mode reasoning_content
    tool_resp = LLMResponse(
        content="",
        reasoning_content="Let's inspect the repo first.",
        tool_calls=[
            ToolCallPayload(
                id="call_r1",
                name="execute_bash",
                arguments_raw='{"command": "ls -la /app"}',
            )
        ],
    )
    action, _ = _make_agent(tool_resp).act([], WHITEBOX_BASH_TOOLS)
    assert action["assistant_message"]["reasoning_content"] == "Let's inspect the repo first."

    # Empty-string reasoning_content must still be preserved as key
    empty_reasoning_resp = LLMResponse(
        content="",
        reasoning_content="",
        tool_calls=[
            ToolCallPayload(
                id="call_r2",
                name="finish",
                arguments_raw='{"summary": "done"}',
            )
        ],
    )
    action_empty, _ = _make_agent(empty_reasoning_resp).act([], WHITEBOX_BASH_TOOLS)
    assert action_empty["assistant_message"]["reasoning_content"] == ""

    # No-tool-call response with reasoning_content also preserves it
    text_resp = LLMResponse(
        content="Thinking out loud",
        reasoning_content="Internal monologue",
    )
    action_text, _ = _make_agent(text_resp).act([], WHITEBOX_BASH_TOOLS)
    assert action_text["assistant_message"]["reasoning_content"] == "Internal monologue"

