"""Unit tests for BaseExternalAgent orchestration and MiniSweAgentAdapter."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import pytest
from docker.errors import NotFound

from tb_eval.agents.adapters.mini_swe_agent import (
    COMPLETION_SENTINEL,
    MiniSweAgentAdapter,
    extract_miniswe_bash_command,
    load_miniswe_traj_file,
    normalize_miniswe_trajectory,
)
from tb_eval.harness.engine import EvalEngine
from tb_eval.harness.trace_store import TraceStore
from tb_eval.pipeline.parser import parse_trace
from tb_eval.sandbox.docker_runner import (
    CONTAINER_TESTS_DIR,
    CONTAINER_VERIFIER_LOG_DIR,
    DockerSandboxRunner,
)
from tb_eval.schemas import LLMResponse, ModelConfig
from tb_eval.task_loader import load_task


def _make_tar_bytes(filename: str, content: str) -> bytes:
    buf = io.BytesIO()
    data = content.encode("utf-8")
    with tarfile.open(fileobj=buf, mode="w") as tar:
        info = tarfile.TarInfo(name=filename)
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class FakeMiniContainer:
    """Mock Docker container verifying isolation and command execution for external agents."""

    def __init__(self, *, reward_value: str = "1\n") -> None:
        self.reward_value = reward_value
        self.events: List[Tuple[str, Any]] = []
        self.removed = False

    def exec_run(self, cmd: Any, **_kwargs: Any) -> SimpleNamespace:
        cmd_str = " ".join(cmd) if isinstance(cmd, list) else str(cmd)
        self.events.append(("exec_run", cmd_str))
        if "LEAK:" in cmd_str or cmd_str.startswith("sh -c mkdir -p "):
            return SimpleNamespace(exit_code=0, output=(b"", b""))
        if COMPLETION_SENTINEL in cmd_str:
            return SimpleNamespace(exit_code=0, output=(f"{COMPLETION_SENTINEL}\n".encode(), b""))
        if "/tests/test.sh" in cmd_str:
            return SimpleNamespace(exit_code=0, output=(b"1 passed\n", b""))
        return SimpleNamespace(exit_code=0, output=(b"fixed\n", b""))

    def put_archive(self, path: str, _data: bytes) -> bool:
        self.events.append(("put_archive", path))
        return True

    def get_archive(self, path: str) -> Tuple[List[bytes], Dict[str, Any]]:
        if path == f"{CONTAINER_VERIFIER_LOG_DIR}/reward.txt":
            return [_make_tar_bytes("reward.txt", self.reward_value)], {"name": "reward.txt"}
        raise NotFound(path)

    def remove(self, force: bool = False) -> None:
        self.removed = True
        self.events.append(("remove", force))


class FakeDockerClient:
    def __init__(self, container: FakeMiniContainer) -> None:
        self.container = container
        self.images = SimpleNamespace(
            build=lambda **_kw: (SimpleNamespace(id="sha256:ext"), []),
            get=lambda img: SimpleNamespace(tags=[img]),
            pull=lambda img: SimpleNamespace(tags=[img]),
            remove=lambda **_kw: None,
        )
        self.containers = SimpleNamespace(run=lambda **_kw: self.container)

    def ping(self) -> bool:
        return True


class ScriptedPlainTextLLM:
    def __init__(self, replies: List[str]) -> None:
        self.config = ModelConfig(name="mock-mini", model_id="mock-mini")
        self.replies = list(replies)
        self.calls: List[List[Dict[str, Any]]] = []

    def chat_completion(self, messages: List[Dict[str, Any]], **kwargs: Any) -> LLMResponse:
        # External mini-swe-agent protocol should NOT pass OpenAI `tools` schema
        assert kwargs.get("tools") is None
        self.calls.append(list(messages))
        text = self.replies.pop(0) if self.replies else f"```bash\necho {COMPLETION_SENTINEL}\n```"
        return LLMResponse(
            content=text,
            prompt_tokens=150,
            completion_tokens=40,
            latency_ms=20.0,
            estimated_cost_usd=0.001,
        )


def test_extract_miniswe_bash_command_edge_cases() -> None:
    cmd, err = extract_miniswe_bash_command("THOUGHT: check files\n```bash\nls -la /app\n```")
    assert cmd == "ls -la /app" and err is None

    # Multiple blocks rejected
    cmd2, err2 = extract_miniswe_bash_command("```bash\nls\n```\n```bash\npwd\n```")
    assert cmd2 is None and err2 is not None and "2 bash code blocks" in err2

    # Missing block rejected
    cmd3, err3 = extract_miniswe_bash_command("I think it is done.")
    assert cmd3 is None and err3 is not None

    # Empty block rejected
    cmd4, err4 = extract_miniswe_bash_command("```bash\n   \n```")
    assert cmd4 is None and err4 is not None


def test_normalize_upstream_miniswe_traj_json_feeds_stage2_parser(tmp_path: Path) -> None:
    raw_traj = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Fix /app/config.json"},
            {"role": "assistant", "content": "THOUGHT: inspect\n```bash\ncat /app/config.json\n```"},
            {"role": "user", "content": "<returncode>0</returncode>\n<output>\n{}\n</output>"},
            {"role": "assistant", "content": "THOUGHT: fix and test\n```bash\ncat > /app/config.json <<'EOF'\n{\"port\": 8080}\nEOF\npython3 -m json.tool /app/config.json\n```"},
            {"role": "user", "content": "<returncode>0</returncode>\n<output>\nok\n</output>"},
            {"role": "assistant", "content": f"THOUGHT: done\n```bash\necho {COMPLETION_SENTINEL}\n```"},
            {"role": "user", "content": f"<returncode>0</returncode>\n<output>\n{COMPLETION_SENTINEL}\n</output>"},
        ],
        "info": {
            "exit_status": "Submitted",
            "model_stats": {"instance_cost": 0.0123, "prompt_tokens": 500, "completion_tokens": 120},
        },
    }
    traj_file = tmp_path / "sample.traj.json"
    traj_file.write_text(json.dumps(raw_traj), encoding="utf-8")

    trace = load_miniswe_traj_file(traj_file, task_id="sample-fix-json", model_name="deepseek-chat")
    assert trace.agent_name == "mini_swe_agent"
    assert trace.outcome.termination_reason == "agent_finish"
    assert len(trace.steps) == 3
    assert trace.steps[0].tool_name == "execute_bash"
    assert trace.steps[0].exit_code == 0
    assert trace.steps[2].tool_name == "finish"
    assert trace.estimated_cost_usd == pytest.approx(0.0123)

    # Seamlessly compatible with Stage 2 deterministic parser
    metrics = parse_trace(trace)
    assert metrics.did_verify_before_finish is True
    assert metrics.inspected_before_edit is True


def test_eval_engine_runs_external_miniswe_agent_with_post_execution_isolation(tmp_path: Path) -> None:
    task_dir = tmp_path / "tasks" / "mini-demo"
    (task_dir / "environment").mkdir(parents=True)
    (task_dir / "tests").mkdir(parents=True)
    (task_dir / "task.toml").write_text('version = "1.0"\n', encoding="utf-8")
    (task_dir / "instruction.md").write_text("Fix /app/config.json\n", encoding="utf-8")
    (task_dir / "environment" / "Dockerfile").write_text("FROM alpine\n", encoding="utf-8")
    (task_dir / "tests" / "test.sh").write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    task = load_task(task_dir)

    fake_container = FakeMiniContainer(reward_value="1\n")
    sandbox_runner = DockerSandboxRunner(docker_client=FakeDockerClient(fake_container))
    llm = ScriptedPlainTextLLM(
        [
            # Step 1: format violation -> should record parse_error and recover
            "Let me fix it right away without a code block.",
            # Step 2: valid bash edit
            "THOUGHT: write fixed file\n```bash\necho fixed > /app/config.json\n```",
            # Step 3: sentinel submit
            f"THOUGHT: verified and done\n```bash\necho {COMPLETION_SENTINEL}\n```",
        ]
    )
    adapter = MiniSweAgentAdapter(llm_client=llm, backend="protocol")  # type: ignore[arg-type]
    store = TraceStore(runs_dir=tmp_path / "runs", run_id="run_ext_mini")
    engine = EvalEngine(sandbox_runner=sandbox_runner)

    traces = engine.run(
        tasks=[task],
        agent=adapter,
        model_config=ModelConfig(name="mock-mini", model_id="mock-mini"),
        trace_store=store,
        max_steps=10,
    )

    assert len(traces) == 1
    tr = traces[0]
    assert tr.run_id == "run_ext_mini"
    assert tr.agent_name == "mini_swe_agent"
    assert tr.scaffold_version == "miniswe_protocol"
    assert tr.outcome.resolved is True
    assert tr.outcome.termination_reason == "agent_finish"
    assert len(tr.steps) == 3
    assert tr.steps[0].parse_error is not None
    assert tr.steps[1].tool_name == "execute_bash"
    assert tr.steps[2].tool_name == "finish"
    assert tr.total_prompt_tokens == 450
    assert tr.estimated_cost_usd == pytest.approx(0.003)

    # Anti-cheat isolation: /tests injected STRICTLY after agent sentinel command, container removed
    assert fake_container.removed is True
    sentinel_idx = [
        idx for idx, ev in enumerate(fake_container.events)
        if ev[0] == "exec_run" and COMPLETION_SENTINEL in ev[1]
    ][0]
    tests_inject_idx = [
        idx for idx, ev in enumerate(fake_container.events)
        if ev[0] == "put_archive" and ev[1] == CONTAINER_TESTS_DIR
    ][0]
    assert sentinel_idx < tests_inject_idx

    # Snapshot records external agent identity and prompt hash
    snap = store.load_config_snapshot()
    assert snap is not None
    assert snap.agent_name == "mini_swe_agent"
    assert snap.prompt_hash == adapter.prompt_hash
