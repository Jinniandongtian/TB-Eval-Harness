"""End-to-end unit tests for EvalEngine (mocked Docker + mocked LLM closed loop)."""

from __future__ import annotations

import io
import tarfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple

import pytest
from docker.errors import NotFound

from tb_eval.agents.whitebox_bash import WhiteboxBashAgent
from tb_eval.harness.engine import EvalEngine
from tb_eval.harness.trace_store import TraceStore
from tb_eval.sandbox.docker_runner import (
    CONTAINER_TESTS_DIR,
    CONTAINER_VERIFIER_LOG_DIR,
    DockerSandboxRunner,
)
from tb_eval.sandbox.verifier import DeterministicContainerVerifier
from tb_eval.schemas import (
    LLMResponse,
    ModelConfig,
    OutcomeRecord,
    SandboxConfig,
    TaskSpec,
    ToolCallPayload,
    TrialTrace,
)
from tb_eval.task_loader import load_task


def _make_tar_bytes(filename: str, content: str) -> bytes:
    buf = io.BytesIO()
    data = content.encode("utf-8")
    with tarfile.open(fileobj=buf, mode="w") as tar:
        info = tarfile.TarInfo(name=filename)
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class ScriptedContainer:
    """Mock Docker container tracking exec order, test injection timing, and removal."""

    def __init__(self, *, reward_value: str = "1\n") -> None:
        self.reward_value = reward_value
        self.events: List[Tuple[str, Any]] = []
        self.removed = False
        self.tests_injected = False

    def exec_run(self, cmd: Any, **kwargs: Any) -> SimpleNamespace:
        cmd_str = " ".join(cmd) if isinstance(cmd, list) else str(cmd)
        self.events.append(("exec_run", cmd_str, kwargs.get("workdir")))

        if "LEAK:" in cmd_str:
            return SimpleNamespace(exit_code=0, output=(b"", b""))
        if cmd_str.startswith("sh -c mkdir -p "):
            return SimpleNamespace(exit_code=0, output=(b"", b""))
        if "/tests/test.sh" in cmd_str:
            return SimpleNamespace(exit_code=0, output=(b"PASSED\n", b""))
        return SimpleNamespace(exit_code=0, output=(b"command output ok\n", b""))

    def put_archive(self, path: str, data: bytes) -> bool:
        self.events.append(("put_archive", path))
        if path == CONTAINER_TESTS_DIR:
            self.tests_injected = True
        return True

    def get_archive(self, path: str) -> Tuple[List[bytes], Dict[str, Any]]:
        if path == f"{CONTAINER_VERIFIER_LOG_DIR}/reward.txt":
            return [_make_tar_bytes("reward.txt", self.reward_value)], {"name": "reward.txt"}
        raise NotFound(path)

    def remove(self, force: bool = False) -> None:
        self.removed = True
        self.events.append(("remove", force))


class ScriptedDockerClient:
    """Mock Docker client spawning fresh ScriptedContainers per trial."""

    def __init__(self, container_factory: Callable[[], ScriptedContainer]) -> None:
        self.container_factory = container_factory
        self.containers_created: List[ScriptedContainer] = []
        self.build_count = 0

        self.images = SimpleNamespace(
            build=self._build,
            get=lambda img: SimpleNamespace(tags=[img]),
            pull=lambda img: SimpleNamespace(tags=[img]),
            remove=lambda **_kw: None,
        )
        self.containers = SimpleNamespace(run=self._run)

    def ping(self) -> bool:
        return True

    def _build(self, **_kwargs: Any) -> Tuple[SimpleNamespace, List[Any]]:
        self.build_count += 1
        return SimpleNamespace(id=f"sha256:img{self.build_count}"), []

    def _run(self, **_kwargs: Any) -> ScriptedContainer:
        c = self.container_factory()
        self.containers_created.append(c)
        return c


class ScriptedLLMClient:
    """Thread-safe scripted mock LLM returning a predefined list of LLMResponses."""

    def __init__(self, responses: List[LLMResponse]) -> None:
        self.responses = list(responses)
        self.calls: List[List[Dict[str, Any]]] = []

    def chat_completion(self, messages: List[Dict[str, Any]], **_kwargs: Any) -> LLMResponse:
        # Snapshot message history passed at each step for assertions.
        self.calls.append(list(messages))
        if not self.responses:
            return LLMResponse(
                tool_calls=[
                    ToolCallPayload(id="call_fallback", name="finish", arguments_raw='{"summary": "done"}')
                ],
                prompt_tokens=50,
                completion_tokens=10,
                latency_ms=10.0,
                estimated_cost_usd=0.0001,
            )
        return self.responses.pop(0)


def _create_sample_task(tmp_path: Path, task_id: str = "demo-task", timeout_sec: int = 120) -> TaskSpec:
    task_dir = tmp_path / task_id
    (task_dir / "environment").mkdir(parents=True)
    (task_dir / "tests").mkdir(parents=True)
    (task_dir / "task.toml").write_text(
        f'version = "1.0"\n[agent]\ntimeout_sec = {timeout_sec}\n', encoding="utf-8"
    )
    (task_dir / "instruction.md").write_text("Fix /app/config.json.\n", encoding="utf-8")
    (task_dir / "environment" / "Dockerfile").write_text("FROM alpine\n", encoding="utf-8")
    (task_dir / "tests" / "test.sh").write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    return load_task(task_dir)


def test_engine_closed_loop_with_parse_error_recovery_and_isolation(tmp_path: Path) -> None:
    task = _create_sample_task(tmp_path / "tasks", "task-recover")
    docker_client = ScriptedDockerClient(lambda: ScriptedContainer(reward_value="1\n"))
    sandbox_runner = DockerSandboxRunner(config=SandboxConfig(), docker_client=docker_client)
    verifier = DeterministicContainerVerifier()

    scripted_llm = ScriptedLLMClient(
        [
            # Step 1: malformed JSON tool call -> must NOT crash, feeds error back to model
            LLMResponse(
                content="Let me inspect",
                tool_calls=[
                    ToolCallPayload(
                        id="call_1",
                        name="execute_bash",
                        arguments_raw='{"command": "ls',  # broken JSON
                    )
                ],
                prompt_tokens=100,
                completion_tokens=20,
                latency_ms=50.0,
                estimated_cost_usd=0.001,
            ),
            # Step 2: valid execute_bash with workdir
            LLMResponse(
                content="Fixing now",
                tool_calls=[
                    ToolCallPayload(
                        id="call_2",
                        name="execute_bash",
                        arguments_raw='{"command": "echo fixed > /app/config.json", "workdir": "/app"}',
                    )
                ],
                prompt_tokens=150,
                completion_tokens=30,
                latency_ms=60.0,
                estimated_cost_usd=0.002,
            ),
            # Step 3: finish
            LLMResponse(
                content="All done",
                tool_calls=[
                    ToolCallPayload(
                        id="call_3",
                        name="finish",
                        arguments_raw='{"summary": "Fixed config.json"}',
                    )
                ],
                prompt_tokens=200,
                completion_tokens=25,
                latency_ms=40.0,
                estimated_cost_usd=0.0015,
            ),
        ]
    )

    agent = WhiteboxBashAgent(llm_client=scripted_llm, scaffold_version="v1")  # type: ignore[arg-type]
    model_cfg = ModelConfig(name="mock-model", model_id="mock-model")
    trace_store = TraceStore(runs_dir=tmp_path / "runs", run_id="run_e2e")

    engine = EvalEngine(sandbox_runner=sandbox_runner, verifier=verifier)
    traces = engine.run(
        tasks=[task],
        agent=agent,
        model_config=model_cfg,
        trace_store=trace_store,
        max_steps=10,
        num_trials=1,
        concurrency=1,
        tasks_dir=str(tmp_path / "tasks"),
    )

    assert len(traces) == 1
    trace = traces[0]
    assert trace.outcome.resolved is True
    assert trace.outcome.termination_reason == "agent_finish"
    assert len(trace.steps) == 3

    # Step 1 recorded parse error & fed back error message to step 2
    assert trace.steps[0].parse_error is not None
    assert "Invalid JSON" in trace.steps[0].parse_error
    assert trace.steps[0].exit_code is None
    assert any(
        m.get("role") == "tool" and "Invalid JSON" in str(m.get("content"))
        for m in scripted_llm.calls[1]
    )

    # Step 2 ran execute_bash
    assert trace.steps[1].tool_name == "execute_bash"
    assert trace.steps[1].tool_args == {
        "command": "echo fixed > /app/config.json",
        "workdir": "/app",
    }
    assert trace.steps[1].exit_code == 0

    # Step 3 finished
    assert trace.steps[2].tool_name == "finish"
    assert trace.total_prompt_tokens == 450
    assert trace.total_completion_tokens == 75
    assert trace.estimated_cost_usd == pytest.approx(0.0045)
    assert trace.instruction == "Fix /app/config.json."
    assert len(trace.messages) >= 8

    # Isolation verified: /tests was injected ONLY after agent commands, container removed
    container = docker_client.containers_created[0]
    assert container.removed is True
    exec_indices = [
        idx
        for idx, ev in enumerate(container.events)
        if ev[0] == "exec_run" and "echo fixed" in ev[1]
    ]
    inject_idx = [
        idx
        for idx, ev in enumerate(container.events)
        if ev[0] == "put_archive" and ev[1] == CONTAINER_TESTS_DIR
    ][0]
    assert exec_indices[0] < inject_idx

    # Snapshot persisted
    snap = trace_store.load_config_snapshot()
    assert snap is not None
    assert snap.prompt_hash == agent.prompt_hash
    assert snap.system_prompt == agent.system_prompt


def test_engine_enforces_max_steps_cutoff_and_still_verifies(tmp_path: Path) -> None:
    task = _create_sample_task(tmp_path / "tasks", "task-loop")
    docker_client = ScriptedDockerClient(lambda: ScriptedContainer(reward_value="0\n"))
    sandbox_runner = DockerSandboxRunner(docker_client=docker_client)

    infinite_bash_responses = [
        LLMResponse(
            tool_calls=[
                ToolCallPayload(id=f"c_{i}", name="execute_bash", arguments_raw='{"command": "pwd"}')
            ],
            prompt_tokens=40,
            completion_tokens=10,
        )
        for i in range(5)
    ]
    scripted_llm = ScriptedLLMClient(infinite_bash_responses)
    agent = WhiteboxBashAgent(llm_client=scripted_llm, scaffold_version="v1")  # type: ignore[arg-type]
    trace_store = TraceStore(runs_dir=tmp_path / "runs", run_id="run_cutoff")

    engine = EvalEngine(sandbox_runner=sandbox_runner)
    traces = engine.run(
        tasks=[task],
        agent=agent,
        model_config=ModelConfig(name="mock", model_id="mock"),
        trace_store=trace_store,
        max_steps=2,
    )

    assert len(traces) == 1
    assert len(traces[0].steps) == 2
    assert traces[0].outcome.termination_reason == "max_steps"
    assert traces[0].outcome.resolved is False
    assert docker_client.containers_created[0].tests_injected is True
    assert docker_client.containers_created[0].removed is True


def test_engine_multi_trial_concurrency_builds_once_and_supports_resume(tmp_path: Path) -> None:
    task = _create_sample_task(tmp_path / "tasks", "task-multi")
    docker_client = ScriptedDockerClient(lambda: ScriptedContainer(reward_value="1\n"))
    sandbox_runner = DockerSandboxRunner(docker_client=docker_client)
    trace_store = TraceStore(runs_dir=tmp_path / "runs", run_id="run_resume")

    # Pre-seed completed trial 0 to simulate an interrupted earlier run.
    preseeded = TrialTrace(
        run_id="run_resume",
        task_id="task-multi",
        trial_idx=0,
        agent_name="whitebox_bash",
        scaffold_version="v1",
        model_name="mock",
        prompt_hash="pre",
        outcome=OutcomeRecord(
            resolved=True,
            verifier_exit_code=0,
            verifier_stdout="preseeded",
            termination_reason="agent_finish",
            reward=1.0,
        ),
    )
    trace_store.append_trace(preseeded)

    # Without resume=True, reusing an existing run_id with traces must fail fast.
    llm = ScriptedLLMClient([])
    agent = WhiteboxBashAgent(llm_client=llm, scaffold_version="v1")  # type: ignore[arg-type]
    engine = EvalEngine(sandbox_runner=sandbox_runner)
    with pytest.raises(ValueError, match="--resume"):
        engine.run(
            tasks=[task],
            agent=agent,
            model_config=ModelConfig(name="mock", model_id="mock"),
            trace_store=trace_store,
            num_trials=3,
            concurrency=2,
            resume=False,
        )

    # With resume=True, only trials 1 and 2 run (image built once, 2 containers launched).
    traces = engine.run(
        tasks=[task],
        agent=agent,
        model_config=ModelConfig(name="mock", model_id="mock"),
        trace_store=trace_store,
        num_trials=3,
        concurrency=2,
        resume=True,
    )
    assert [t.trial_idx for t in traces] == [0, 1, 2]
    assert docker_client.build_count == 1
    assert len(docker_client.containers_created) == 2

    # Second resume is a complete no-op (idempotent).
    traces_again = engine.run(
        tasks=[task],
        agent=agent,
        model_config=ModelConfig(name="mock", model_id="mock"),
        trace_store=trace_store,
        num_trials=3,
        concurrency=2,
        resume=True,
    )
    assert len(traces_again) == 3
    assert len(docker_client.containers_created) == 2


def test_engine_enforces_total_task_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    task = _create_sample_task(tmp_path / "tasks", "task-timeout", timeout_sec=10)
    docker_client = ScriptedDockerClient(lambda: ScriptedContainer(reward_value="0\n"))
    sandbox_runner = DockerSandboxRunner(docker_client=docker_client)

    now = [0.0]
    monkeypatch.setattr("tb_eval.harness.engine.time.monotonic", lambda: now[0])

    class SlowLLMClient(ScriptedLLMClient):
        def chat_completion(self, messages: List[Dict[str, Any]], **kwargs: Any) -> LLMResponse:
            resp = super().chat_completion(messages, **kwargs)
            # Advance virtual clock past task.timeout_sec=10 during step 1.
            now[0] += 12.0
            return resp

    llm = SlowLLMClient(
        [
            LLMResponse(
                tool_calls=[
                    ToolCallPayload(id="c1", name="execute_bash", arguments_raw='{"command": "sleep 1"}')
                ]
            ),
            LLMResponse(
                tool_calls=[
                    ToolCallPayload(id="c2", name="finish", arguments_raw='{"summary": "never reached"}')
                ]
            ),
        ]
    )
    agent = WhiteboxBashAgent(llm_client=llm, scaffold_version="v1")  # type: ignore[arg-type]
    trace_store = TraceStore(runs_dir=tmp_path / "runs", run_id="run_timeout")
    engine = EvalEngine(sandbox_runner=sandbox_runner)

    traces = engine.run(
        tasks=[task],
        agent=agent,
        model_config=ModelConfig(name="mock", model_id="mock"),
        trace_store=trace_store,
        max_steps=10,
    )

    assert len(traces) == 1
    assert len(traces[0].steps) == 1
    assert traces[0].outcome.termination_reason == "timeout"
    assert docker_client.containers_created[0].tests_injected is True
    assert docker_client.containers_created[0].removed is True


def test_engine_replays_reasoning_content_in_multi_turn_tool_loop(tmp_path: Path) -> None:
    task = _create_sample_task(tmp_path / "tasks", "task-reasoning")
    docker_client = ScriptedDockerClient(lambda: ScriptedContainer(reward_value="1\n"))
    sandbox_runner = DockerSandboxRunner(docker_client=docker_client)

    llm = ScriptedLLMClient(
        [
            LLMResponse(
                content="",
                reasoning_content="Step 1 thinking before bash",
                tool_calls=[
                    ToolCallPayload(
                        id="c1",
                        name="execute_bash",
                        arguments_raw='{"command": "ls -la /app"}',
                    )
                ],
            ),
            LLMResponse(
                content="",
                reasoning_content="Step 2 thinking before finish",
                tool_calls=[
                    ToolCallPayload(
                        id="c2",
                        name="finish",
                        arguments_raw='{"summary": "completed"}',
                    )
                ],
            ),
        ]
    )
    agent = WhiteboxBashAgent(llm_client=llm, scaffold_version="v1")  # type: ignore[arg-type]
    trace_store = TraceStore(runs_dir=tmp_path / "runs", run_id="run_reasoning")
    engine = EvalEngine(sandbox_runner=sandbox_runner)

    traces = engine.run(
        tasks=[task],
        agent=agent,
        model_config=ModelConfig(name="deepseek-flash", model_id="deepseek-flash"),
        trace_store=trace_store,
        max_steps=5,
    )

    assert len(traces) == 1
    assert traces[0].outcome.resolved is True
    # Verify step 2 API request received step 1's assistant message with reasoning_content intact
    step2_messages = llm.calls[1]
    asst_msgs = [m for m in step2_messages if m.get("role") == "assistant"]
    assert len(asst_msgs) == 1
    assert asst_msgs[0]["reasoning_content"] == "Step 1 thinking before bash"
    # Saved trace messages also preserve reasoning_content for Single-Step replay
    saved_asst = [m for m in traces[0].messages if m.get("role") == "assistant"]
    assert [m["reasoning_content"] for m in saved_asst] == [
        "Step 1 thinking before bash",
        "Step 2 thinking before finish",
    ]


