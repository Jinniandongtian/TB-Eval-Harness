"""Docker container lifecycle, anti-cheat isolation, and safe command execution."""

from __future__ import annotations

import io
import os
import re
import shlex
import tarfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Set, Tuple

import docker
from docker.errors import APIError, BuildError, DockerException, ImageNotFound, NotFound

from tb_eval.schemas import CommandResult, OracleTaskResult, SandboxConfig, TaskSpec

if TYPE_CHECKING:
    from tb_eval.sandbox.verifier import BaseVerifier


CONTAINER_TESTS_DIR = "/tests"
CONTAINER_SOLUTION_DIR = "/solution"
CONTAINER_VERIFIER_LOG_DIR = "/logs/verifier"

# Paths that MUST NOT exist inside the container while an agent is executing.
FORBIDDEN_CONTAINER_PATHS: Tuple[str, ...] = (
    CONTAINER_TESTS_DIR,
    CONTAINER_SOLUTION_DIR,
)

# Top-level entries stripped from build context if Dockerfile resides at task root (legacy v1).
LEGACY_BUILD_EXCLUDE_NAMES: Set[str] = {
    "tests",
    "solution",
    "solution.sh",
    "run-tests.sh",
    "task.toml",
    "task.yaml",
    "task.yml",
    "instruction.md",
}

_TAG_INVALID_RE = re.compile(r"[^a-z0-9._-]+")


class SandboxError(RuntimeError):
    """Raised when Docker daemon operations or container execution fail."""


class SandboxIsolationError(SandboxError):
    """Raised when anti-cheat isolation checks fail inside a sandbox container."""


def truncate_output(text: str, max_chars: int = 4000) -> Tuple[str, bool]:
    """Truncate long command output while preserving both head and tail context.

    Returns `(output_text, was_truncated)`.
    """
    if len(text) <= max_chars:
        return text, False

    if max_chars <= 40:
        return text[:max_chars], True

    total = len(text)
    omitted = total - max_chars
    head_len = 0
    tail_len = 0
    marker = ""

    # Two iterations converge on the exact omitted character count.
    for _ in range(3):
        marker = f"\n... [truncated {omitted} chars] ...\n"
        keep = max_chars - len(marker)
        if keep <= 1:
            return text[:max_chars], True
        head_len = keep // 2
        tail_len = keep - head_len
        omitted = total - head_len - tail_len

    result = f"{text[:head_len]}{marker}{text[total - tail_len :]}"
    if len(result) > max_chars:
        result = result[:max_chars]
    return result, True


def sanitize_image_tag(prefix: str, task_id: str) -> str:
    """Build a valid lowercase Docker image tag for a task."""
    clean_prefix = _TAG_INVALID_RE.sub("-", prefix.lower()).strip(".-") or "tb-eval"
    clean_task = _TAG_INVALID_RE.sub("-", task_id.lower()).strip(".-") or "task"
    # Keep repository name well within Docker limits.
    clean_task = clean_task[:80].rstrip(".-") or "task"
    return f"{clean_prefix}-{clean_task}:latest"


def build_timeout_command(cmd: str, timeout_sec: int) -> List[str]:
    """Wrap a shell command with container-side `timeout` and closed stdin to prevent hangs."""
    if timeout_sec <= 0:
        raise ValueError(f"timeout_sec must be > 0, got {timeout_sec}")

    quoted_cmd = shlex.quote(cmd)
    wrapper = (
        "_tb_sh=$(command -v bash || command -v sh); "
        "if command -v timeout >/dev/null 2>&1; then "
        "  if timeout --version >/dev/null 2>&1; then "
        f"    exec timeout --signal=TERM --kill-after=5 {int(timeout_sec)} \"$_tb_sh\" -c {quoted_cmd} < /dev/null; "
        "  else "
        f"    exec timeout {int(timeout_sec)} \"$_tb_sh\" -c {quoted_cmd} < /dev/null; "
        "  fi; "
        "else "
        f"  exec \"$_tb_sh\" -c {quoted_cmd} < /dev/null; "
        "fi"
    )
    return ["sh", "-c", wrapper]


def create_tar_archive_from_dir(
    source_dir: str | Path,
    *,
    exclude_names: Optional[Set[str]] = None,
    make_scripts_executable: bool = True,
) -> bytes:
    """Pack a directory into an in-memory tar stream suitable for Docker API calls."""
    root = Path(source_dir).resolve()
    if not root.is_dir():
        raise SandboxError(f"Source directory does not exist: {root}")

    excluded = exclude_names or set()
    buffer = io.BytesIO()

    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for item in sorted(root.rglob("*")):
            rel = item.relative_to(root)
            if rel.parts and rel.parts[0] in excluded:
                continue
            if "__pycache__" in rel.parts:
                continue

            arcname = rel.as_posix()
            tarinfo = tar.gettarinfo(str(item), arcname=arcname)
            if make_scripts_executable and item.is_file() and item.suffix == ".sh":
                tarinfo.mode = (tarinfo.mode | 0o755) & 0o777

            if item.is_file() and not item.is_symlink():
                with item.open("rb") as fh:
                    tar.addfile(tarinfo, fh)
            else:
                tar.addfile(tarinfo)

    return buffer.getvalue()


def create_tar_archive_from_file(
    source_file: str | Path,
    *,
    arcname: Optional[str] = None,
    make_executable: bool = False,
) -> bytes:
    """Pack a single file into an in-memory tar stream for `put_archive`."""
    path = Path(source_file).resolve()
    if not path.is_file():
        raise SandboxError(f"Source file does not exist: {path}")

    target_name = arcname or path.name
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        tarinfo = tar.gettarinfo(str(path), arcname=target_name)
        if make_executable or path.suffix == ".sh":
            tarinfo.mode = (tarinfo.mode | 0o755) & 0o777
        with path.open("rb") as fh:
            tar.addfile(tarinfo, fh)

    return buffer.getvalue()


def extract_file_from_tar_stream(tar_chunks: Iterable[bytes]) -> Optional[bytes]:
    """Extract the first regular file's bytes from a Docker `get_archive` byte stream."""
    raw = b"".join(tar_chunks)
    if not raw:
        return None
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:*") as tar:
        for member in tar.getmembers():
            if member.isfile():
                extracted = tar.extractfile(member)
                if extracted is not None:
                    return extracted.read()
    return None


class SandboxSession:
    """Active isolated Docker container session with guaranteed cleanup on exit."""

    def __init__(
        self,
        container: Any,
        task: TaskSpec,
        config: SandboxConfig,
    ) -> None:
        self.container = container
        self.task = task
        self.config = config
        self._closed = False

    def __enter__(self) -> SandboxSession:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def verify_isolation(
        self, forbidden_paths: Iterable[str] = FORBIDDEN_CONTAINER_PATHS
    ) -> None:
        """Assert that neither tests nor solution artifacts exist inside the container."""
        paths = list(forbidden_paths)
        probe_cmd = (
            f"for p in {' '.join(shlex.quote(p) for p in paths)}; do "
            'if [ -e "$p" ]; then echo "LEAK:$p"; fi; '
            "done"
        )
        result = self.container.exec_run(
            cmd=["sh", "-c", probe_cmd],
            demux=True,
            stdin=False,
        )
        stdout_bytes, _ = self._unpack_exec_output(result.output)
        stdout_text = stdout_bytes.decode("utf-8", errors="replace").strip()
        leaked = [
            line.removeprefix("LEAK:").strip()
            for line in stdout_text.splitlines()
            if line.startswith("LEAK:")
        ]
        if leaked:
            raise SandboxIsolationError(
                f"[{self.task.task_id}] Anti-cheat isolation violation: "
                f"forbidden path(s) already present in container before execution: {', '.join(leaked)}"
            )

    def exec_command(
        self,
        cmd: str,
        *,
        timeout_sec: Optional[int] = None,
        max_output_chars: Optional[int] = None,
        truncate: bool = True,
        env: Optional[Dict[str, str]] = None,
        workdir: Optional[str] = None,
    ) -> CommandResult:
        """Run a shell command inside the container with timeout enforcement and output truncation."""
        effective_timeout = timeout_sec or self.config.default_step_timeout_sec
        effective_max_chars = max_output_chars or self.config.max_output_chars
        wrapped_cmd = build_timeout_command(cmd, effective_timeout)

        start = time.monotonic()
        exec_kwargs: Dict[str, Any] = {
            "cmd": wrapped_cmd,
            "demux": True,
            "stdin": False,
        }
        if env:
            exec_kwargs["environment"] = env
        if workdir:
            exec_kwargs["workdir"] = workdir

        try:
            raw_result = self.container.exec_run(**exec_kwargs)
        except DockerException as exc:
            raise SandboxError(
                f"[{self.task.task_id}] Failed to execute command in container: {exc}"
            ) from exc

        elapsed_s = time.monotonic() - start
        exit_code = int(raw_result.exit_code) if raw_result.exit_code is not None else -1
        stdout_bytes, stderr_bytes = self._unpack_exec_output(raw_result.output)
        stdout = stdout_bytes.decode("utf-8", errors="replace")
        stderr = stderr_bytes.decode("utf-8", errors="replace")

        combined_raw = self._combine_streams(stdout, stderr)
        # GNU timeout exits 124 (or 137 after --kill-after); BusyBox timeout exits 124 or 143.
        timed_out = exit_code == 124 or (
            exit_code in (137, 143) and elapsed_s >= effective_timeout * 0.95
        )
        if timed_out:
            timeout_note = f"\n[Command timed out after {effective_timeout}s]"
            combined_raw = (combined_raw + timeout_note).strip()

        truncated = False
        combined_out = combined_raw
        if truncate:
            combined_out, truncated = truncate_output(combined_raw, effective_max_chars)
            stdout, _ = truncate_output(stdout, effective_max_chars)
            stderr, _ = truncate_output(stderr, effective_max_chars)

        return CommandResult(
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            combined_output=combined_out,
            timed_out=timed_out,
            truncated=truncated,
            duration_ms=round(elapsed_s * 1000.0, 2),
        )

    def inject_directory(
        self,
        local_dir: str | Path,
        container_dest_dir: str,
        *,
        make_scripts_executable: bool = True,
    ) -> None:
        """Copy a host directory into the container using Docker `put_archive`."""
        tar_bytes = create_tar_archive_from_dir(
            local_dir, make_scripts_executable=make_scripts_executable
        )
        self._ensure_dir(container_dest_dir)
        ok = self.container.put_archive(container_dest_dir, tar_bytes)
        if not ok:
            raise SandboxError(
                f"[{self.task.task_id}] Docker put_archive failed for {local_dir} -> {container_dest_dir}"
            )

    def inject_file(
        self,
        local_file: str | Path,
        container_dest_dir: str,
        *,
        dest_filename: Optional[str] = None,
        make_executable: bool = False,
    ) -> None:
        """Copy a single host file into the container using Docker `put_archive`."""
        tar_bytes = create_tar_archive_from_file(
            local_file, arcname=dest_filename, make_executable=make_executable
        )
        self._ensure_dir(container_dest_dir)
        ok = self.container.put_archive(container_dest_dir, tar_bytes)
        if not ok:
            raise SandboxError(
                f"[{self.task.task_id}] Docker put_archive failed for {local_file} -> {container_dest_dir}"
            )

    def remove_path(self, container_path: str) -> None:
        """Remove a file or directory inside the container."""
        self.container.exec_run(
            cmd=["sh", "-c", f"rm -rf {shlex.quote(container_path)}"],
            stdin=False,
        )

    def read_file(self, container_path: str) -> Optional[str]:
        """Read a UTF-8 text file from the container via `get_archive`, returning None if missing."""
        try:
            chunks, _stat = self.container.get_archive(container_path)
        except NotFound:
            return None
        except APIError as exc:
            if getattr(exc, "status_code", None) == 404:
                return None
            raise SandboxError(
                f"[{self.task.task_id}] Failed to read container file {container_path}: {exc}"
            ) from exc

        content = extract_file_from_tar_stream(chunks)
        if content is None:
            return None
        return content.decode("utf-8", errors="replace")

    def close(self) -> None:
        """Force-remove the container. Safe to call multiple times."""
        if self._closed:
            return
        self._closed = True
        try:
            self.container.remove(force=True)
        except NotFound:
            pass
        except DockerException:
            # Best-effort force removal; avoid masking the original exception in `finally`.
            pass

    def _ensure_dir(self, container_dir: str) -> None:
        res = self.container.exec_run(
            cmd=["sh", "-c", f"mkdir -p {shlex.quote(container_dir)}"],
            stdin=False,
        )
        if res.exit_code not in (0, None):
            raise SandboxError(
                f"[{self.task.task_id}] Failed to create container directory {container_dir} "
                f"(exit={res.exit_code})"
            )

    @staticmethod
    def _unpack_exec_output(output: Any) -> Tuple[bytes, bytes]:
        if output is None:
            return b"", b""
        if isinstance(output, tuple) and len(output) == 2:
            out_b = output[0] or b""
            err_b = output[1] or b""
            return out_b, err_b
        if isinstance(output, bytes):
            return output, b""
        if isinstance(output, str):
            return output.encode("utf-8", errors="replace"), b""
        return b"", b""

    @staticmethod
    def _combine_streams(stdout: str, stderr: str) -> str:
        if stdout and stderr:
            sep = "" if stdout.endswith("\n") else "\n"
            return f"{stdout}{sep}[stderr]\n{stderr}"
        return stdout or stderr


class DockerSandboxRunner:
    """Manages Docker image builds, isolated container sessions, and Oracle self-checks."""

    def __init__(
        self,
        config: Optional[SandboxConfig] = None,
        docker_client: Optional[Any] = None,
    ) -> None:
        self.config = config or SandboxConfig()
        self._client = docker_client

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = self._connect_docker_client()
        return self._client

    @staticmethod
    def _connect_docker_client() -> Any:
        """Connect to Docker daemon, probing common macOS fallback sockets if needed."""
        errors: List[str] = []

        try:
            client = docker.from_env()
            client.ping()
            return client
        except DockerException as exc:
            errors.append(f"from_env(): {exc}")

        if not os.environ.get("DOCKER_HOST"):
            home = Path.home()
            fallback_sockets = [
                home / ".docker" / "run" / "docker.sock",
                home / ".colima" / "default" / "docker.sock",
                home / ".orbstack" / "run" / "docker.sock",
            ]
            for sock in fallback_sockets:
                if sock.exists():
                    try:
                        client = docker.DockerClient(base_url=f"unix://{sock}")
                        client.ping()
                        return client
                    except DockerException as exc:
                        errors.append(f"{sock}: {exc}")

        raise SandboxError(
            "Unable to connect to Docker daemon. Ensure Docker Desktop or Colima is running "
            "(or set DOCKER_HOST). Details: " + "; ".join(errors)
        )

    def build_image(
        self,
        task: TaskSpec,
        *,
        nocache: bool = False,
    ) -> Tuple[str, float]:
        """Build (or verify prebuilt) Docker image for a task without leaking tests or solutions."""
        start = time.monotonic()

        use_prebuilt = bool(
            task.docker_image
            and (self.config.prefer_prebuilt_image or not task.dockerfile_path)
        )
        if use_prebuilt and task.docker_image:
            try:
                self.client.images.get(task.docker_image)
            except ImageNotFound:
                try:
                    self.client.images.pull(task.docker_image)
                except DockerException as exc:
                    raise SandboxError(
                        f"[{task.task_id}] Failed to pull prebuilt image '{task.docker_image}': {exc}"
                    ) from exc
            return task.docker_image, round(time.monotonic() - start, 3)

        if not task.dockerfile_path:
            raise SandboxError(
                f"[{task.task_id}] No Dockerfile path or prebuilt image specified"
            )

        image_tag = sanitize_image_tag(self.config.image_prefix, task.task_id)
        dockerfile_path = Path(task.dockerfile_path).resolve()
        context_dir = (
            Path(task.build_context_dir).resolve()
            if task.build_context_dir
            else dockerfile_path.parent
        )
        task_root = Path(task.task_dir).resolve()

        try:
            if context_dir == task_root:
                # Legacy v1 layout: Dockerfile sits at task root alongside tests/ & solution/.
                # Filter sensitive files out of an in-memory tar build context so they never
                # enter any Docker image layer.
                context_tar = create_tar_archive_from_dir(
                    context_dir,
                    exclude_names=LEGACY_BUILD_EXCLUDE_NAMES,
                    make_scripts_executable=False,
                )
                self.client.images.build(
                    fileobj=io.BytesIO(context_tar),
                    custom_context=True,
                    dockerfile=dockerfile_path.relative_to(context_dir).as_posix(),
                    tag=image_tag,
                    rm=True,
                    forcerm=True,
                    nocache=nocache,
                    timeout=task.build_timeout_sec,
                )
            else:
                # Harbor layout: Dockerfile sits in environment/, physically separate from tests/ & solution/.
                self.client.images.build(
                    path=str(context_dir),
                    dockerfile=dockerfile_path.relative_to(context_dir).as_posix(),
                    tag=image_tag,
                    rm=True,
                    forcerm=True,
                    nocache=nocache,
                    timeout=task.build_timeout_sec,
                )
        except (BuildError, APIError, DockerException) as exc:
            raise SandboxError(
                f"[{task.task_id}] Docker image build failed: {exc}"
            ) from exc

        return image_tag, round(time.monotonic() - start, 3)

    def start_session(
        self,
        task: TaskSpec,
        image_tag: str,
        *,
        enforce_isolation: bool = True,
    ) -> SandboxSession:
        """Start an isolated container for a task and verify no tests/solutions leaked into it."""
        memory_mb = task.memory_mb or self.config.default_memory_mb
        cpus = task.cpus or self.config.default_cpus

        run_kwargs: Dict[str, Any] = {
            "image": image_tag,
            "entrypoint": ["tail", "-f", "/dev/null"],
            "command": [],
            "detach": True,
            "tty": False,
            "stdin_open": False,
            "mem_limit": f"{memory_mb}m",
            "nano_cpus": int(cpus * 1_000_000_000),
            "network_mode": self.config.network_mode,
            "labels": {
                "managed_by": "tb-eval-harness",
                "task_id": task.task_id,
            },
        }
        if self.config.pids_limit is not None:
            run_kwargs["pids_limit"] = self.config.pids_limit

        try:
            container = self.client.containers.run(**run_kwargs)
        except DockerException as exc:
            raise SandboxError(
                f"[{task.task_id}] Failed to start sandbox container from '{image_tag}': {exc}"
            ) from exc

        session = SandboxSession(container=container, task=task, config=self.config)
        if enforce_isolation:
            try:
                session.verify_isolation()
            except Exception:
                session.close()
                raise
        return session

    def remove_image(self, image_tag: str) -> None:
        """Best-effort removal of a built task image."""
        try:
            self.client.images.remove(image=image_tag, force=True)
        except (ImageNotFound, NotFound, DockerException):
            pass

    def run_oracle(
        self,
        task: TaskSpec,
        verifier: Optional[BaseVerifier] = None,
        *,
        nocache: bool = False,
        remove_image: bool = False,
    ) -> OracleTaskResult:
        """Execute a task's Oracle reference solution in an isolated container and verify it.

        Workflow:
        1. Build image (with tests/ and solution/ excluded).
        2. Start clean container and verify anti-cheat isolation (no /tests or /solution).
        3. Inject solution via `put_archive` -> run `solve.sh` with timeout -> remove `/solution`.
        4. Hand container to verifier (injects `tests/` post-execution and runs test suite).
        5. Always force-remove the container in `finally`.
        """
        from tb_eval.sandbox.verifier import DeterministicContainerVerifier

        active_verifier = verifier or DeterministicContainerVerifier()
        total_start = time.monotonic()

        if not task.solution_script_path:
            return OracleTaskResult(
                task_id=task.task_id,
                format_version=task.format_version,
                passed=False,
                error=f"[{task.task_id}] Task has no Oracle solution script (solution/solve.sh or solution.sh)",
                total_time_s=round(time.monotonic() - total_start, 3),
            )

        solution_path = Path(task.solution_script_path).resolve()
        if not solution_path.is_file():
            return OracleTaskResult(
                task_id=task.task_id,
                format_version=task.format_version,
                passed=False,
                error=f"[{task.task_id}] Solution script not found: {solution_path}",
                total_time_s=round(time.monotonic() - total_start, 3),
            )

        image_tag: Optional[str] = None
        build_time_s = 0.0
        solution_time_s = 0.0
        verify_time_s = 0.0

        try:
            image_tag, build_time_s = self.build_image(task, nocache=nocache)

            with self.start_session(task, image_tag, enforce_isolation=True) as session:
                # Inject Oracle solution into /solution only for Oracle mode.
                if task.solution_dir and Path(task.solution_dir).is_dir():
                    session.inject_directory(task.solution_dir, CONTAINER_SOLUTION_DIR)
                    container_solution_script = (
                        f"{CONTAINER_SOLUTION_DIR}/"
                        f"{solution_path.relative_to(Path(task.solution_dir).resolve()).as_posix()}"
                    )
                else:
                    session.inject_file(
                        solution_path,
                        CONTAINER_SOLUTION_DIR,
                        dest_filename=solution_path.name,
                        make_executable=True,
                    )
                    container_solution_script = f"{CONTAINER_SOLUTION_DIR}/{solution_path.name}"

                sol_start = time.monotonic()
                quoted_script = shlex.quote(container_solution_script)
                sol_cmd = (
                    f"if command -v bash >/dev/null 2>&1; then "
                    f"bash {quoted_script}; else sh {quoted_script}; fi"
                )
                sol_result = session.exec_command(
                    sol_cmd,
                    timeout_sec=task.timeout_sec,
                )
                solution_time_s = round(time.monotonic() - sol_start, 3)

                # Clean up /solution before verification so tests observe a clean post-task state.
                session.remove_path(CONTAINER_SOLUTION_DIR)

                ver_start = time.monotonic()
                outcome = active_verifier.verify(
                    task,
                    session,
                    termination_reason="timeout" if sol_result.timed_out else "oracle_done",
                )
                verify_time_s = round(time.monotonic() - ver_start, 3)

            return OracleTaskResult(
                task_id=task.task_id,
                format_version=task.format_version,
                passed=bool(outcome.resolved),
                solution_exit_code=sol_result.exit_code,
                solution_timed_out=sol_result.timed_out,
                solution_output=sol_result.combined_output,
                outcome=outcome,
                build_time_s=build_time_s,
                solution_time_s=solution_time_s,
                verify_time_s=verify_time_s,
                total_time_s=round(time.monotonic() - total_start, 3),
            )
        except Exception as exc:
            return OracleTaskResult(
                task_id=task.task_id,
                format_version=task.format_version,
                passed=False,
                build_time_s=build_time_s,
                solution_time_s=solution_time_s,
                verify_time_s=verify_time_s,
                total_time_s=round(time.monotonic() - total_start, 3),
                error=str(exc),
            )
        finally:
            used_prebuilt = bool(
                task.docker_image
                and (self.config.prefer_prebuilt_image or not task.dockerfile_path)
            )
            if remove_image and image_tag and not used_prebuilt:
                self.remove_image(image_tag)
