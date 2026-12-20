"""Agent abstractions, OpenAI-compatible client, and whitebox Bash agent."""

from tb_eval.agents.base import BaseExternalAgent, BaseStepAgent, compute_prompt_hash
from tb_eval.agents.llm_client import (
    LLMClientError,
    OpenAICompatibleClient,
    load_model_config,
)
from tb_eval.agents.whitebox_bash import (
    NO_TOOL_CALL_SENTINEL,
    SUPPORTED_SCAFFOLD_VERSIONS,
    V1_SYSTEM_PROMPT,
    WHITEBOX_BASH_TOOLS,
    WhiteboxBashAgent,
)

__all__ = [
    "BaseExternalAgent",
    "BaseStepAgent",
    "LLMClientError",
    "NO_TOOL_CALL_SENTINEL",
    "OpenAICompatibleClient",
    "SUPPORTED_SCAFFOLD_VERSIONS",
    "V1_SYSTEM_PROMPT",
    "WHITEBOX_BASH_TOOLS",
    "WhiteboxBashAgent",
    "compute_prompt_hash",
    "load_model_config",
]
