"""Agent abstractions, OpenAI-compatible client, and whitebox Bash agent."""

from tb_eval.agents.adapters.mini_swe_agent import (
    COMPLETION_SENTINEL,
    MINI_SWE_SYSTEM_PROMPT,
    MiniSweAgentAdapter,
    extract_miniswe_bash_command,
    load_miniswe_traj_file,
    normalize_miniswe_trajectory,
)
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
    "COMPLETION_SENTINEL",
    "LLMClientError",
    "MINI_SWE_SYSTEM_PROMPT",
    "MiniSweAgentAdapter",
    "NO_TOOL_CALL_SENTINEL",
    "OpenAICompatibleClient",
    "SUPPORTED_SCAFFOLD_VERSIONS",
    "V1_SYSTEM_PROMPT",
    "WHITEBOX_BASH_TOOLS",
    "WhiteboxBashAgent",
    "compute_prompt_hash",
    "extract_miniswe_bash_command",
    "load_miniswe_traj_file",
    "load_model_config",
    "normalize_miniswe_trajectory",
]
