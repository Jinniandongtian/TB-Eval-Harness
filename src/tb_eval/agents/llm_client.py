"""OpenAI-compatible LLM client with exponential backoff retry and cost tracking."""

from __future__ import annotations

import os
import random
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import yaml
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    BadRequestError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)

from tb_eval.schemas import LLMResponse, ModelConfig, ToolCallPayload


class LLMClientError(RuntimeError):
    """Raised on configuration or unrecoverable LLM API failures."""


def load_model_config(
    model_name: str,
    models_yaml_path: Optional[str | Path] = None,
    *,
    temperature_override: Optional[float] = None,
) -> ModelConfig:
    """Resolve a ModelConfig from `models.yaml` and environment variables.

    Precedence for base_url:
      1. `<model.base_url_env>` environment variable (if set)
      2. `OPENAI_BASE_URL` environment variable (if set)
      3. `default_base_url` from `models.yaml`
      4. `None` (OpenAI SDK default endpoint)

    If `model_name` is not listed in `models.yaml`, an ad-hoc OpenAI-compatible
    ModelConfig is constructed using `OPENAI_API_KEY` and `OPENAI_BASE_URL`.
    """
    entry: Optional[Dict[str, Any]] = None
    canonical_name = model_name

    if models_yaml_path is not None:
        cfg_path = Path(models_yaml_path).expanduser()
        if cfg_path.is_file():
            raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
            models_map = raw.get("models", {}) if isinstance(raw, dict) else {}
            if isinstance(models_map, dict):
                if model_name in models_map and isinstance(models_map[model_name], dict):
                    entry = dict(models_map[model_name])
                else:
                    # Also allow matching directly by model_id.
                    for key, val in models_map.items():
                        if isinstance(val, dict) and val.get("model_id") == model_name:
                            canonical_name = str(key)
                            entry = dict(val)
                            break

    if entry is None:
        base_url = os.environ.get("OPENAI_BASE_URL") or None
        return ModelConfig(
            name=model_name,
            model_id=model_name,
            base_url=base_url,
            api_key_env="OPENAI_API_KEY",
            base_url_env="OPENAI_BASE_URL",
            temperature=temperature_override if temperature_override is not None else 0.0,
        )

    base_url_env = entry.get("base_url_env") or "OPENAI_BASE_URL"
    resolved_base_url = (
        os.environ.get(base_url_env)
        or os.environ.get("OPENAI_BASE_URL")
        or entry.get("default_base_url")
        or entry.get("base_url")
        or None
    )

    temperature = (
        temperature_override
        if temperature_override is not None
        else float(entry.get("temperature", 0.0))
    )

    return ModelConfig(
        name=canonical_name,
        model_id=str(entry.get("model_id", canonical_name)),
        base_url=str(resolved_base_url).strip() if resolved_base_url else None,
        api_key_env=str(entry.get("api_key_env", "OPENAI_API_KEY")),
        base_url_env=str(base_url_env),
        temperature=temperature,
        max_tokens=entry.get("max_tokens"),
        timeout_sec=float(entry.get("timeout_sec", 120.0)),
        max_retries=int(entry.get("max_retries", 5)),
        input_cost_per_1m_usd=float(entry.get("input_cost_per_1m_usd", 0.0)),
        cached_input_cost_per_1m_usd=(
            float(entry["cached_input_cost_per_1m_usd"])
            if entry.get("cached_input_cost_per_1m_usd") is not None
            else None
        ),
        output_cost_per_1m_usd=float(entry.get("output_cost_per_1m_usd", 0.0)),
    )


def _is_retryable_exception(exc: Exception) -> bool:
    if isinstance(
        exc,
        (RateLimitError, InternalServerError, APITimeoutError, APIConnectionError, TimeoutError),
    ):
        return True
    if isinstance(exc, APIStatusError):
        status = getattr(exc, "status_code", None)
        return status == 429 or (isinstance(status, int) and status >= 500)
    return False


class OpenAICompatibleClient:
    """Unified OpenAI-compatible client with exponential backoff and cost accounting."""

    def __init__(
        self,
        model_config: ModelConfig,
        *,
        openai_client: Optional[Any] = None,
        base_backoff_s: float = 1.0,
        max_backoff_s: float = 32.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        jitter_fn: Callable[[float, float], float] = random.uniform,
    ) -> None:
        self.config = model_config
        self._client = openai_client
        self.base_backoff_s = base_backoff_s
        self.max_backoff_s = max_backoff_s
        self._sleep = sleep_fn
        self._jitter = jitter_fn

    @property
    def client(self) -> Any:
        if self._client is None:
            api_key = self._resolve_api_key()
            client_kwargs: Dict[str, Any] = {
                "api_key": api_key,
                "timeout": self.config.timeout_sec,
                # Disable SDK internal retries so our explicit backoff loop is the single source of truth.
                "max_retries": 0,
            }
            if self.config.base_url:
                client_kwargs["base_url"] = self.config.base_url
            self._client = OpenAI(**client_kwargs)
        return self._client

    def _resolve_api_key(self) -> str:
        candidates = [self.config.api_key_env]
        if "OPENAI_API_KEY" not in candidates:
            candidates.append("OPENAI_API_KEY")

        for env_name in candidates:
            val = os.environ.get(env_name)
            if val and val.strip():
                return val.strip()

        raise LLMClientError(
            f"Missing API key for model '{self.config.name}'. "
            f"Set environment variable {' or '.join(candidates)}."
        )

    def compute_cost_usd(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        *,
        cached_prompt_tokens: int = 0,
    ) -> float:
        """Compute estimated USD cost from configured per-1M token pricing (cache-aware when configured)."""
        effective_cached = max(0, min(cached_prompt_tokens, prompt_tokens))
        uncached_prompt = prompt_tokens - effective_cached
        cached_rate = (
            self.config.cached_input_cost_per_1m_usd
            if self.config.cached_input_cost_per_1m_usd is not None
            else self.config.input_cost_per_1m_usd
        )
        input_cost = (
            (uncached_prompt / 1_000_000.0) * self.config.input_cost_per_1m_usd
            + (effective_cached / 1_000_000.0) * cached_rate
        )
        output_cost = (completion_tokens / 1_000_000.0) * self.config.output_cost_per_1m_usd
        return round(input_cost + output_cost, 8)

    def chat_completion(
        self,
        messages: List[Dict[str, Any]],
        *,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        parallel_tool_calls: Optional[bool] = None,
    ) -> LLMResponse:
        """Execute a chat completion with exponential backoff retry on 429/5xx/timeouts."""
        kwargs: Dict[str, Any] = {
            "model": self.config.model_id,
            "messages": messages,
            "temperature": self.config.temperature if temperature is None else temperature,
        }
        effective_max_tokens = self.config.max_tokens if max_tokens is None else max_tokens
        if effective_max_tokens is not None:
            kwargs["max_tokens"] = effective_max_tokens
        if tools:
            kwargs["tools"] = tools
            if tool_choice is not None:
                kwargs["tool_choice"] = tool_choice
            if parallel_tool_calls is not None:
                kwargs["parallel_tool_calls"] = parallel_tool_calls

        max_attempts = self.config.max_retries + 1
        last_exc: Optional[Exception] = None

        for attempt in range(max_attempts):
            start = time.monotonic()
            try:
                raw_resp = self.client.chat.completions.create(**kwargs)
                latency_ms = round((time.monotonic() - start) * 1000.0, 2)
                return self._parse_response(raw_resp, latency_ms)
            except BadRequestError as exc:
                err_lower = str(exc).lower()
                # Some OpenAI-compatible endpoints reject `parallel_tool_calls`; drop it once cleanly.
                if "parallel_tool_calls" in kwargs and "parallel_tool_calls" in err_lower:
                    kwargs.pop("parallel_tool_calls", None)
                    continue
                # DeepSeek thinking mode requires `reasoning_content` on historical assistant turns;
                # conversely, strict OpenAI endpoints reject unknown `reasoning_content`.
                if "reasoning_content" in err_lower:
                    cur_msgs = kwargs.get("messages") or []
                    if any(
                        m.get("role") == "assistant" and "reasoning_content" not in m
                        for m in cur_msgs
                    ) and ("must be passed" in err_lower or "missing" in err_lower):
                        kwargs["messages"] = [
                            {**m, "reasoning_content": ""}
                            if (m.get("role") == "assistant" and "reasoning_content" not in m)
                            else m
                            for m in cur_msgs
                        ]
                        continue
                    if any("reasoning_content" in m for m in cur_msgs):
                        kwargs["messages"] = [
                            {k: v for k, v in m.items() if k != "reasoning_content"}
                            for m in cur_msgs
                        ]
                        continue
                raise LLMClientError(
                    f"LLM request rejected (400 BadRequest) for model '{self.config.model_id}': {exc}"
                ) from exc
            except Exception as exc:
                last_exc = exc
                if not _is_retryable_exception(exc) or attempt >= max_attempts - 1:
                    raise LLMClientError(
                        f"LLM call failed after {attempt + 1} attempt(s) "
                        f"for model '{self.config.model_id}': {exc}"
                    ) from exc

                delay = min(self.max_backoff_s, self.base_backoff_s * (2**attempt))
                jitter = self._jitter(0.0, delay * 0.25)
                self._sleep(delay + jitter)

        raise LLMClientError(
            f"LLM call exhausted retries for model '{self.config.model_id}': {last_exc}"
        )

    def _parse_response(self, raw_resp: Any, latency_ms: float) -> LLMResponse:
        choices = getattr(raw_resp, "choices", None) or []
        if not choices:
            raise LLMClientError(
                f"LLM response contained no choices for model '{self.config.model_id}'"
            )

        choice = choices[0]
        message = getattr(choice, "message", None)
        content = getattr(message, "content", None) if message is not None else None
        reasoning_content: Optional[str] = None
        if message is not None:
            raw_reasoning = getattr(message, "reasoning_content", None)
            if raw_reasoning is None:
                model_extra = getattr(message, "model_extra", None)
                if isinstance(model_extra, dict) and "reasoning_content" in model_extra:
                    raw_reasoning = model_extra["reasoning_content"]
            if raw_reasoning is not None:
                reasoning_content = str(raw_reasoning)

        raw_tool_calls = getattr(message, "tool_calls", None) or []
        tool_calls: List[ToolCallPayload] = []
        for idx, tc in enumerate(raw_tool_calls):
            fn = getattr(tc, "function", None)
            tc_id = getattr(tc, "id", None) or f"call_{idx}"
            fn_name = getattr(fn, "name", "") if fn is not None else ""
            fn_args = getattr(fn, "arguments", "") if fn is not None else ""
            if fn_args is None:
                fn_args = ""
            tool_calls.append(
                ToolCallPayload(
                    id=str(tc_id),
                    name=str(fn_name),
                    arguments_raw=str(fn_args),
                )
            )

        usage = getattr(raw_resp, "usage", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0
        cached_prompt_tokens = self._extract_cached_prompt_tokens(usage)
        cost = self.compute_cost_usd(
            prompt_tokens,
            completion_tokens,
            cached_prompt_tokens=cached_prompt_tokens,
        )

        return LLMResponse(
            content=content,
            reasoning_content=reasoning_content,
            tool_calls=tool_calls,
            prompt_tokens=prompt_tokens,
            cached_prompt_tokens=cached_prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            estimated_cost_usd=cost,
            finish_reason=getattr(choice, "finish_reason", None),
            raw_model=getattr(raw_resp, "model", None),
        )

    @staticmethod
    def _extract_cached_prompt_tokens(usage: Any) -> int:
        """Extract prompt cache hit tokens across OpenAI and DeepSeek response schemas."""
        if usage is None:
            return 0
        # OpenAI standard: usage.prompt_tokens_details.cached_tokens
        details = getattr(usage, "prompt_tokens_details", None)
        if details is not None:
            val = (
                details.get("cached_tokens")
                if isinstance(details, dict)
                else getattr(details, "cached_tokens", None)
            )
            if val:
                return int(val)
        # DeepSeek native field: usage.prompt_cache_hit_tokens (direct or in model_extra)
        direct = getattr(usage, "prompt_cache_hit_tokens", None)
        if direct:
            return int(direct)
        extra = getattr(usage, "model_extra", None)
        if isinstance(extra, dict) and extra.get("prompt_cache_hit_tokens"):
            return int(extra["prompt_cache_hit_tokens"])
        return 0
