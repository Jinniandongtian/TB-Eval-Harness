"""Unit tests for OpenAICompatibleClient config loading, retries, and cost accounting."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, List
from unittest.mock import MagicMock

import httpx
import pytest
from openai import APITimeoutError, AuthenticationError, BadRequestError, InternalServerError, RateLimitError

from tb_eval.agents.llm_client import (
    LLMClientError,
    OpenAICompatibleClient,
    load_model_config,
)
from tb_eval.schemas import ModelConfig


def _mock_httpx_response(status_code: int) -> httpx.Response:
    req = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    return httpx.Response(status_code=status_code, request=req)


def _mock_completion(
    *,
    content: str | None = "Checking files",
    tool_calls: List[Any] | None = None,
    prompt_tokens: int = 1000,
    completion_tokens: int = 250,
    reasoning_content: str | None = None,
) -> SimpleNamespace:
    msg = SimpleNamespace(
        content=content,
        tool_calls=tool_calls or [],
        reasoning_content=reasoning_content,
    )
    choice = SimpleNamespace(message=msg, finish_reason="tool_calls" if tool_calls else "stop")
    usage = SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
    return SimpleNamespace(choices=[choice], usage=usage, model="deepseek-chat")


def test_load_model_config_from_models_yaml_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    models_yaml = repo_root / "configs" / "models.yaml"

    monkeypatch.delenv("DEEPSEEK_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    cfg = load_model_config("deepseek-chat", models_yaml)
    assert cfg.name == "deepseek-chat"
    assert cfg.model_id == "deepseek-chat"
    assert cfg.base_url == "https://api.deepseek.com/v1"
    assert cfg.input_cost_per_1m_usd == pytest.approx(0.27)
    assert cfg.output_cost_per_1m_usd == pytest.approx(1.10)

    # Env var overrides YAML default_base_url
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://proxy.internal/v1")
    cfg_override = load_model_config("deepseek-chat", models_yaml, temperature_override=0.3)
    assert cfg_override.base_url == "https://proxy.internal/v1"
    assert cfg_override.temperature == pytest.approx(0.3)

    # Ad-hoc model name falls back cleanly to OPENAI_BASE_URL / OPENAI_API_KEY
    monkeypatch.setenv("OPENAI_BASE_URL", "https://vllm.local/v1")
    adhoc = load_model_config("my-local-qwen", models_yaml)
    assert adhoc.model_id == "my-local-qwen"
    assert adhoc.base_url == "https://vllm.local/v1"
    assert adhoc.api_key_env == "OPENAI_API_KEY"


def test_missing_api_key_raises_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    cfg = ModelConfig(name="deepseek-chat", model_id="deepseek-chat", api_key_env="DEEPSEEK_API_KEY")
    client = OpenAICompatibleClient(cfg)
    with pytest.raises(LLMClientError, match="DEEPSEEK_API_KEY"):
        _ = client.client


def test_chat_completion_parses_usage_cost_and_tool_calls() -> None:
    tc = SimpleNamespace(
        id="call_abc",
        function=SimpleNamespace(name="execute_bash", arguments='{"command": "ls -la"}'),
    )
    fake_sdk = MagicMock()
    fake_sdk.chat.completions.create.return_value = _mock_completion(
        content="Listing files",
        reasoning_content="Need to inspect /app first",
        tool_calls=[tc],
        prompt_tokens=2000,
        completion_tokens=500,
    )

    cfg = ModelConfig(
        name="deepseek-chat",
        model_id="deepseek-chat",
        input_cost_per_1m_usd=1.0,
        output_cost_per_1m_usd=2.0,
    )
    client = OpenAICompatibleClient(cfg, openai_client=fake_sdk)
    resp = client.chat_completion([{"role": "user", "content": "hi"}])

    assert resp.prompt_tokens == 2000
    assert resp.completion_tokens == 500
    assert resp.latency_ms >= 0.0
    # 2000/1e6 * 1.0 + 500/1e6 * 2.0 = 0.002 + 0.001 = 0.003
    assert resp.estimated_cost_usd == pytest.approx(0.003)
    assert resp.reasoning_content == "Need to inspect /app first"
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].id == "call_abc"
    assert resp.tool_calls[0].name == "execute_bash"


def test_exponential_backoff_retries_on_429_5xx_and_timeout() -> None:
    sleeps: List[float] = []
    fake_sdk = MagicMock()
    fake_sdk.chat.completions.create.side_effect = [
        RateLimitError("rate limited", response=_mock_httpx_response(429), body=None),
        InternalServerError("server error", response=_mock_httpx_response(502), body=None),
        APITimeoutError(request=httpx.Request("POST", "https://api.example.com")),
        _mock_completion(content="Recovered"),
    ]

    cfg = ModelConfig(name="test", model_id="test", max_retries=4)
    client = OpenAICompatibleClient(
        cfg,
        openai_client=fake_sdk,
        base_backoff_s=1.0,
        max_backoff_s=16.0,
        sleep_fn=sleeps.append,
        jitter_fn=lambda _a, _b: 0.0,
    )
    resp = client.chat_completion([{"role": "user", "content": "ping"}])

    assert resp.content == "Recovered"
    assert fake_sdk.chat.completions.create.call_count == 4
    assert sleeps == [1.0, 2.0, 4.0]


def test_non_retryable_auth_error_fails_fast() -> None:
    sleeps: List[float] = []
    fake_sdk = MagicMock()
    fake_sdk.chat.completions.create.side_effect = AuthenticationError(
        "invalid key", response=_mock_httpx_response(401), body=None
    )

    cfg = ModelConfig(name="test", model_id="test", max_retries=3)
    client = OpenAICompatibleClient(cfg, openai_client=fake_sdk, sleep_fn=sleeps.append)

    with pytest.raises(LLMClientError, match="after 1 attempt"):
        client.chat_completion([{"role": "user", "content": "ping"}])
    assert sleeps == []
    assert fake_sdk.chat.completions.create.call_count == 1


def test_drops_parallel_tool_calls_param_if_provider_rejects_it() -> None:
    fake_sdk = MagicMock()
    fake_sdk.chat.completions.create.side_effect = [
        BadRequestError(
            "Unknown parameter: parallel_tool_calls",
            response=_mock_httpx_response(400),
            body=None,
        ),
        _mock_completion(content="Worked without parallel_tool_calls"),
    ]

    cfg = ModelConfig(name="qwen", model_id="qwen", max_retries=2)
    client = OpenAICompatibleClient(cfg, openai_client=fake_sdk)
    resp = client.chat_completion(
        [{"role": "user", "content": "hi"}],
        tools=[{"type": "function", "function": {"name": "execute_bash"}}],
        parallel_tool_calls=False,
    )
    assert resp.content == "Worked without parallel_tool_calls"
    assert fake_sdk.chat.completions.create.call_count == 2
    second_call_kwargs = fake_sdk.chat.completions.create.call_args_list[1].kwargs
    assert "parallel_tool_calls" not in second_call_kwargs
