"""Unit tests for DockerSandboxRunner, SandboxSession, and DeterministicContainerVerifier."""

from __future__ import annotations

import io
import tarfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple

import pytest
from docker.errors import NotFound

from tb_eval.sandbox.docker_runner import (
    CONTAINER_SOLUTION_DIR,
    CONTAINER_TESTS_DIR,
    CONTAINER_VERIFIER_LOG_DIR,
    LEGACY_BUILD_EXCLUDE_NAMES,
    DockerSandboxRunner,
    SandboxIsolationError,
    SandboxSession,
    build_timeout_command,
    create_tar_archive_from_dir,
    sanitize_image_tag,
    truncate_output,
)
from tb_eval.sandbox.verifier import DeterministicContainerVerifier
from tb_eval.schemas import SandboxConfig
from tb_eval.task_loader import load_task


def _make_tar_with_single_file(filename: str, content: str) -> bytes:
    buf = io.BytesIO()
    data = content.encode("utf-8")
    with tarfile.open(fileobj=buf, mode="w") as tar:
        info = tarfile.TarInfo(name=filename)
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class FakeContainer:
    """In-memory fake Docker container that records lifecycle events & archives."""

    def __init__(
        self,
        *,
        leaked_paths: Optional[List[str]] = None,
        exec_handler: Optional[Callable[[Any, Dict[str, Any]], Tuple[int, Tuple[bytes, bytes]]]] = None,
        files: Optional[Dict[str, str]] = None,
    ) -> None:
        self.leaked_paths = leaked_paths or []
        self.exec_handler = exec_handler
        self.files: Dict[str, str] = dict(files or {})
        self.events: List[Tuple[str, Any]] = []
        self.injected_archives: List[Tuple[str, List[str]]] = []
        self.removed = False
        self.remove_force_flag: Optional[bool] = None

    def exec_run(self, cmd: Any, **kwargs: Any) -> SimpleNamespace:
        self.events.append(("exec_run", cmd, kwargs))
        cmd_str = " ".join(cmd) if isinstance(cmd, list) else str(cmd)

        if "LEAK:" in cmd_str:
            out = "".join(f"LEAK:{p}\n" for p in self.leaked_paths).encode("utf-8")
            return SimpleNamespace(exit_code=0, output=(out, b""))

        if cmd_str.startswith("sh -c rm -rf "):
            target = cmd_str.removeprefix("sh -c rm -rf ").strip("'\"")
            self.events.append(("removed_path", target))
            return SimpleNamespace(exit_code=0, output=(b"", b""))

        if cmd_str.startswith("sh -c mkdir -p "):
            return SimpleNamespace(exit_code=0, output=(b"", b""))

        if self.exec_handler is not None:
            exit_code, output = self.exec_handler(cmd, kwargs)
            return SimpleNamespace(exit_code=exit_code, output=output)

        return SimpleNamespace(exit_code=0, output=(b"ok\n", b""))

    def put_archive(self, path: str, data: bytes) -> bool:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as tar:
            members = [m.name for m in tar.getmembers()]
        self.injected_archives.append((path, members))
        self.events.append(("put_archive", path, members))
        return True

    def get_archive(self, path: str) -> Tuple[List[bytes], Dict[str, Any]]:
        if path not in self.files:
            raise NotFound(f"No such file: {path}")
        tar_bytes = _make_tar_with_single_file(Path(path).name, self.files[path])
        return [tar_bytes], {"name": Path(path).name}

    def remove(self, force: bool = False) -> None:
        self.removed = True
        self.remove_force_flag = force
        self.events.append(("remove", force))


class FakeDockerClient:
    """In-memory fake Docker SDK client recording builds and container runs."""

    def __init__(self, container: FakeContainer) -> None:
        self.container = container
        self.build_calls: List[Dict[str, Any]] = []
        self.run_calls: List[Dict[str, Any]] = []
        self.removed_images: List[str] = []

        self.images = SimpleNamespace(
            build=self._build_image,
            get=lambda img: SimpleNamespace(tags=[img]),
            pull=lambda img: SimpleNamespace(tags=[img]),
            remove=self._remove_image,
        )
        self.containers = SimpleNamespace(run=self._run_container)

    def ping(self) -> bool:
        return True

    def _build_image(self, **kwargs: Any) -> Tuple[SimpleNamespace, List[Dict[str, Any]]]:
        recorded = dict(kwargs)
        if "fileobj" in kwargs and kwargs["fileobj"] is not None:
            raw = kwargs["fileobj"].read()
            with tarfile.open(fileobj=io.BytesIO(raw), mode="r:*") as tar:
                recorded["tar_members"] = [m.name for m in tar.getmembers()]
        self.build_calls.append(recorded)
        return SimpleNamespace(id="sha256:fake"), []

    def _remove_image(self, image: str, force: bool = False) -> None:
        self.removed_images.append(image)

    def _run_container(self, **kwargs: Any) -> FakeContainer:
        self.run_calls.append(kwargs)
        return self.container


# ---------------------------------------------------------------------------
# Pure helper tests
# ---------------------------------------------------------------------------


def test_truncate_output_preserves_head_and_tail() -> None:
    short = "hello world"
    out, truncated = truncate_output(short, max_chars=100)
    assert out == short
    assert truncated is False

    long_text = ("A" * 3000) + ("M" * 4000) + ("Z" * 3000)
    out, truncated = truncate_output(long_text, max_chars=400)
    assert truncated is True
    assert len(out) <= 400
    assert out.startswith("AAAA")
    assert out.endswith("ZZZZ")
    assert "... [truncated " in out


def test_sanitize_image_tag() -> None:
    assert sanitize_image_tag("tb-eval", "Fix_Git/History 01") == "tb-eval-fix_git-history-01:latest"


def test_build_timeout_command_quotes_safely() -> None:
    cmd = build_timeout_command("echo 'hello $USER'\nwc -l", timeout_sec=45)
    assert cmd[:2] == ["sh", "-c"]
    wrapper = cmd[2]
    assert "timeout --signal=TERM --kill-after=5 45" in wrapper
    assert "< /dev/null" in wrapper
    assert "hello $USER" in wrapper

    with pytest.raises(ValueError):
        build_timeout_command("echo hi", timeout_sec=0)


def test_create_tar_archive_excludes_sensitive_dirs_and_sets_executable(tmp_path: Path) -> None:
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_outputs.py").write_text("assert True\n", encoding="utf-8")
    (tmp_path / "solution").mkdir()
    (tmp_path / "solution" / "solve.sh").write_text("#!/bin/bash\n", encoding="utf-8")
    (tmp_path / "Dockerfile").write_text("FROM alpine\n", encoding="utf-8")
    (tmp_path / "app.sh").write_text("#!/bin/bash\necho hi\n", encoding="utf-8")

    tar_bytes = create_tar_archive_from_dir(
        tmp_path,
        exclude_names=LEGACY_BUILD_EXCLUDE_NAMES,
        make_scripts_executable=True,
    )
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:*") as tar:
        members = {m.name: m for m in tar.getmembers()}

    assert "Dockerfile" in members
    assert "app.sh" in members
    assert members["app.sh"].mode & 0o111 == 0o111
    assert not any(name.startswith("tests") for name in members)
    assert not any(name.startswith("solution") for name in members)


# ---------------------------------------------------------------------------
# Isolation, timeout, cleanup, and verifier tests
# ---------------------------------------------------------------------------


def test_isolation_violation_raises_and_forces_container_removal(tmp_path: Path) -> None:
    task_dir = tmp_path / "leaky-task"
    (task_dir / "environment").mkdir(parents=True)
    (task_dir / "tests").mkdir(parents=True)
    (task_dir / "task.toml").write_text('version = "1.0"\n', encoding="utf-8")
    (task_dir / "instruction.md").write_text("Do task\n", encoding="utf-8")
    (task_dir / "environment" / "Dockerfile").write_text("FROM alpine\n", encoding="utf-8")
    (task_dir / "tests" / "test_outputs.py").write_text("def test_x(): pass\n", encoding="utf-8")
    task = load_task(task_dir)

    fake_container = FakeContainer(leaked_paths=["/tests"])
    client = FakeDockerClient(fake_container)
    runner = DockerSandboxRunner(docker_client=client)

    with pytest.raises(SandboxIsolationError, match="/tests"):
        runner.start_session(task, "tb-eval-leaky-task:latest", enforce_isolation=True)

    assert fake_container.removed is True
    assert fake_container.remove_force_flag is True


def test_session_context_manager_cleans_up_container_on_exception(tmp_path: Path) -> None:
    task_dir = tmp_path / "cleanup-task"
    (task_dir / "environment").mkdir(parents=True)
    (task_dir / "tests").mkdir(parents=True)
    (task_dir / "task.toml").write_text('version = "1.0"\n', encoding="utf-8")
    (task_dir / "instruction.md").write_text("Do task\n", encoding="utf-8")
    (task_dir / "environment" / "Dockerfile").write_text("FROM alpine\n", encoding="utf-8")
    (task_dir / "tests" / "test_outputs.py").write_text("def test_x(): pass\n", encoding="utf-8")
    task = load_task(task_dir)

    fake_container = FakeContainer()
    client = FakeDockerClient(fake_container)
    runner = DockerSandboxRunner(docker_client=client)

    with pytest.raises(RuntimeError, match="boom"):
        with runner.start_session(task, "img:latest") as session:
            assert isinstance(session, SandboxSession)
            raise RuntimeError("boom")

    assert fake_container.removed is True
    assert fake_container.remove_force_flag is True


def test_exec_command_detects_timeout_and_truncates_output(tmp_path: Path) -> None:
    task_dir = tmp_path / "timeout-task"
    (task_dir / "environment").mkdir(parents=True)
    (task_dir / "tests").mkdir(parents=True)
    (task_dir / "task.toml").write_text('version = "1.0"\n', encoding="utf-8")
    (task_dir / "instruction.md").write_text("Do task\n", encoding="utf-8")
    (task_dir / "environment" / "Dockerfile").write_text("FROM alpine\n", encoding="utf-8")
    (task_dir / "tests" / "test_outputs.py").write_text("def test_x(): pass\n", encoding="utf-8")
    task = load_task(task_dir)

    def handler(_cmd: Any, _kwargs: Dict[str, Any]) -> Tuple[int, Tuple[bytes, bytes]]:
        return 124, (b"x" * 6000, b"err details")

    fake_container = FakeContainer(exec_handler=handler)
    session = SandboxSession(
        container=fake_container,
        task=task,
        config=SandboxConfig(max_output_chars=500),
    )

    res = session.exec_command("sleep 999", timeout_sec=2)
    assert res.exit_code == 124
    assert res.timed_out is True
    assert res.truncated is True
    assert len(res.combined_output) <= 500
    assert "[Command timed out after 2s]" in res.combined_output


def test_legacy_build_filters_tests_and_solution_out_of_build_context(tmp_path: Path) -> None:
    task_dir = tmp_path / "legacy-build-task"
    (task_dir / "tests").mkdir(parents=True)
    (task_dir / "task.yaml").write_text("instruction: Fix it\n", encoding="utf-8")
    (task_dir / "Dockerfile").write_text("FROM alpine\nCOPY . /app\n", encoding="utf-8")
    (task_dir / "app.py").write_text("print('hi')\n", encoding="utf-8")
    (task_dir / "solution.sh").write_text("#!/bin/bash\n", encoding="utf-8")
    (task_dir / "run-tests.sh").write_text("#!/bin/bash\n", encoding="utf-8")
    (task_dir / "tests" / "test_outputs.py").write_text("def test_a(): pass\n", encoding="utf-8")
    task = load_task(task_dir)

    client = FakeDockerClient(FakeContainer())
    runner = DockerSandboxRunner(docker_client=client)
    tag, _ = runner.build_image(task)

    assert tag == "tb-eval-legacy-build-task:latest"
    assert len(client.build_calls) == 1
    build_call = client.build_calls[0]
    assert build_call["custom_context"] is True
    members = build_call["tar_members"]
    assert "Dockerfile" in members
    assert "app.py" in members
    assert "solution.sh" not in members
    assert "run-tests.sh" not in members
    assert not any(m.startswith("tests") for m in members)


def test_run_oracle_enforces_strict_sequence_and_reads_harbor_reward(tmp_path: Path) -> None:
    task_dir = tmp_path / "oracle-seq-task"
    (task_dir / "environment").mkdir(parents=True)
    (task_dir / "solution").mkdir(parents=True)
    (task_dir / "tests").mkdir(parents=True)
    (task_dir / "task.toml").write_text('version = "1.0"\n', encoding="utf-8")
    (task_dir / "instruction.md").write_text("Fix app\n", encoding="utf-8")
    (task_dir / "environment" / "Dockerfile").write_text("FROM alpine\n", encoding="utf-8")
    (task_dir / "solution" / "solve.sh").write_text("#!/bin/bash\necho solved\n", encoding="utf-8")
    (task_dir / "tests" / "test.sh").write_text("#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n", encoding="utf-8")
    (task_dir / "tests" / "test_outputs.py").write_text("def test_a(): pass\n", encoding="utf-8")
    task = load_task(task_dir)

    fake_container = FakeContainer(
        files={f"{CONTAINER_VERIFIER_LOG_DIR}/reward.txt": "1\n"}
    )
    client = FakeDockerClient(fake_container)
    runner = DockerSandboxRunner(docker_client=client)

    result = runner.run_oracle(task, verifier=DeterministicContainerVerifier())
    assert result.passed is True
    assert result.error is None
    assert result.solution_exit_code == 0
    assert result.outcome is not None
    assert result.outcome.resolved is True
    assert result.outcome.reward == 1.0
    assert result.outcome.verifier_details["reward_source"] == "reward.txt"
    assert result.outcome.termination_reason == "oracle_done"
    assert fake_container.removed is True

    # Verify strict anti-cheat order:
    # 1. put_archive /solution happens BEFORE put_archive /tests
    # 2. /solution is removed BEFORE /tests is injected
    event_tags = [
        (e[0], e[1]) if e[0] in ("put_archive", "removed_path", "remove") else (e[0], "")
        for e in fake_container.events
    ]
    idx_inject_solution = event_tags.index(("put_archive", CONTAINER_SOLUTION_DIR))
    idx_remove_solution = event_tags.index(("removed_path", CONTAINER_SOLUTION_DIR))
    idx_inject_tests = event_tags.index(("put_archive", CONTAINER_TESTS_DIR))
    idx_remove_container = event_tags.index(("remove", True))

    assert idx_inject_solution < idx_remove_solution < idx_inject_tests < idx_remove_container


def test_verifier_respects_harbor_reward_zero_even_when_exit_code_zero(tmp_path: Path) -> None:
    """Harbor test.sh scripts often exit 0 after writing `0` to /logs/verifier/reward.txt."""
    task_dir = tmp_path / "reward-zero-task"
    (task_dir / "environment").mkdir(parents=True)
    (task_dir / "tests").mkdir(parents=True)
    (task_dir / "task.toml").write_text('version = "1.0"\n', encoding="utf-8")
    (task_dir / "instruction.md").write_text("Fix app\n", encoding="utf-8")
    (task_dir / "environment" / "Dockerfile").write_text("FROM alpine\n", encoding="utf-8")
    (task_dir / "tests" / "test.sh").write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    task = load_task(task_dir)

    fake_container = FakeContainer(
        files={f"{CONTAINER_VERIFIER_LOG_DIR}/reward.txt": "0\n"}
    )
    session = SandboxSession(fake_container, task, SandboxConfig())
    outcome = DeterministicContainerVerifier().verify(task, session)

    assert outcome.verifier_exit_code == 0
    assert outcome.resolved is False
    assert outcome.reward == 0.0
    assert outcome.verifier_details["reward_source"] == "reward.txt"


def test_verifier_falls_back_to_exit_code_when_no_reward_file(tmp_path: Path) -> None:
    task_dir = tmp_path / "exit-code-task"
    (task_dir / "environment").mkdir(parents=True)
    (task_dir / "tests").mkdir(parents=True)
    (task_dir / "task.toml").write_text('version = "1.0"\n', encoding="utf-8")
    (task_dir / "instruction.md").write_text("Fix app\n", encoding="utf-8")
    (task_dir / "environment" / "Dockerfile").write_text("FROM alpine\n", encoding="utf-8")
    (task_dir / "tests" / "test_outputs.py").write_text("def test_a(): pass\n", encoding="utf-8")
    task = load_task(task_dir)

    def fail_pytest(cmd: Any, _kwargs: Dict[str, Any]) -> Tuple[int, Tuple[bytes, bytes]]:
        cmd_str = " ".join(cmd)
        if "pytest" in cmd_str:
            return 1, (b"1 failed\n", b"")
        return 0, (b"", b"")

    fake_container = FakeContainer(exec_handler=fail_pytest)
    session = SandboxSession(fake_container, task, SandboxConfig())
    outcome = DeterministicContainerVerifier().verify(task, session)

    assert outcome.resolved is False
    assert outcome.verifier_exit_code == 1
    assert outcome.reward == 0.0
    assert outcome.verifier_details["reward_source"] == "exit_code"


def test_start_session_overrides_entrypoint_and_clears_command(tmp_path: Path) -> None:
    task_dir = tmp_path / "entrypoint-task"
    (task_dir / "environment").mkdir(parents=True)
    (task_dir / "tests").mkdir(parents=True)
    (task_dir / "task.toml").write_text('version = "1.0"\n', encoding="utf-8")
    (task_dir / "instruction.md").write_text("Fix app\n", encoding="utf-8")
    (task_dir / "environment" / "Dockerfile").write_text(
        'FROM alpine\nENTRYPOINT ["/bin/custom"]\nCMD ["--serve"]\n', encoding="utf-8"
    )
    (task_dir / "tests" / "test_outputs.py").write_text("def test_a(): pass\n", encoding="utf-8")
    task = load_task(task_dir)

    client = FakeDockerClient(FakeContainer())
    runner = DockerSandboxRunner(docker_client=client)
    with runner.start_session(task, "tb-eval-entrypoint-task:latest"):
        pass

    assert len(client.run_calls) == 1
    assert client.run_calls[0]["entrypoint"] == ["tail", "-f", "/dev/null"]
    assert client.run_calls[0]["command"] == []


def test_prefer_prebuilt_image_skips_dockerfile_build(tmp_path: Path) -> None:
    task_dir = tmp_path / "prebuilt-pref-task"
    (task_dir / "environment").mkdir(parents=True)
    (task_dir / "tests").mkdir(parents=True)
    (task_dir / "task.toml").write_text(
        '[environment]\ndocker_image = "ghcr.io/example/task:v1"\n', encoding="utf-8"
    )
    (task_dir / "instruction.md").write_text("Fix app\n", encoding="utf-8")
    (task_dir / "environment" / "Dockerfile").write_text("FROM alpine\n", encoding="utf-8")
    (task_dir / "tests" / "test_outputs.py").write_text("def test_a(): pass\n", encoding="utf-8")
    task = load_task(task_dir)

    client = FakeDockerClient(FakeContainer())
    runner = DockerSandboxRunner(
        config=SandboxConfig(prefer_prebuilt_image=True),
        docker_client=client,
    )
    tag, _ = runner.build_image(task)

    assert tag == "ghcr.io/example/task:v1"
    assert len(client.build_calls) == 0


def test_verifier_preserves_long_pytest_output_up_to_16000_chars(tmp_path: Path) -> None:
    task_dir = tmp_path / "long-pytest-task"
    (task_dir / "environment").mkdir(parents=True)
    (task_dir / "tests").mkdir(parents=True)
    (task_dir / "task.toml").write_text('version = "1.0"\n', encoding="utf-8")
    (task_dir / "instruction.md").write_text("Fix app\n", encoding="utf-8")
    (task_dir / "environment" / "Dockerfile").write_text("FROM alpine\n", encoding="utf-8")
    (task_dir / "tests" / "test_outputs.py").write_text("def test_a(): pass\n", encoding="utf-8")
    task = load_task(task_dir)

    long_traceback = ("E   AssertionError: line\n" * 400)  # ~10,000 chars (> 4000, < 16000)

    def fail_long(cmd: Any, _kwargs: Dict[str, Any]) -> Tuple[int, Tuple[bytes, bytes]]:
        if "pytest" in " ".join(cmd):
            return 1, (long_traceback.encode("utf-8"), b"")
        return 0, (b"", b"")

    fake_container = FakeContainer(exec_handler=fail_long)
    session = SandboxSession(fake_container, task, SandboxConfig(max_output_chars=4000))
    verifier = DeterministicContainerVerifier()
    assert verifier.max_output_chars == 16_000

    outcome = verifier.verify(task, session)
    assert outcome.resolved is False
    assert len(outcome.verifier_stdout) == len(long_traceback)
    assert "... [truncated" not in outcome.verifier_stdout

