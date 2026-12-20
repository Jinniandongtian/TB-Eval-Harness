"""Thread-safe JSONL trace persistence, resume indexing, and experiment fingerprinting."""

from __future__ import annotations

import os
import subprocess
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Set, Tuple

from pydantic import ValidationError

from tb_eval.schemas import RunConfigSnapshot, TrialTrace


def get_git_fingerprint(cwd: Optional[str | Path] = None) -> Tuple[str, Optional[bool]]:
    """Return `(git_commit_sha, is_dirty)` for the current repository, or `('unknown', None)`."""
    work_dir = str(Path(cwd).resolve()) if cwd else None
    try:
        commit_proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=work_dir,
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if commit_proc.returncode != 0:
            return "unknown", None
        commit = commit_proc.stdout.strip() or "unknown"

        status_proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=work_dir,
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        dirty = bool(status_proc.stdout.strip()) if status_proc.returncode == 0 else None
        return commit, dirty
    except (OSError, subprocess.SubprocessError):
        return "unknown", None


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


class TraceStore:
    """Manages `runs/<run_id>/traces.jsonl` and `runs/<run_id>/config_snapshot.json`."""

    def __init__(self, runs_dir: str | Path, run_id: str) -> None:
        self.runs_dir = Path(runs_dir).expanduser().resolve()
        self.run_id = run_id
        self.run_dir = self.runs_dir / run_id
        self.traces_path = self.run_dir / "traces.jsonl"
        self.snapshot_path = self.run_dir / "config_snapshot.json"
        self._lock = threading.Lock()

    def ensure_dir(self) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)

    def has_existing_traces(self) -> bool:
        return self.traces_path.is_file() and self.traces_path.stat().st_size > 0

    def append_trace(self, trace: TrialTrace) -> None:
        """Thread-safely append a single TrialTrace line and flush/fsync to disk."""
        line = trace.model_dump_json() + "\n"
        with self._lock:
            self.ensure_dir()
            with self.traces_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
                os.fsync(fh.fileno())

    def load_traces(self, *, skip_corrupted: bool = False) -> List[TrialTrace]:
        """Load all TrialTrace records from `traces.jsonl`."""
        with self._lock:
            if not self.traces_path.is_file():
                return []
            traces: List[TrialTrace] = []
            with self.traces_path.open("r", encoding="utf-8") as fh:
                for line_no, raw_line in enumerate(fh, start=1):
                    stripped = raw_line.strip()
                    if not stripped:
                        continue
                    try:
                        traces.append(TrialTrace.model_validate_json(stripped))
                    except (ValidationError, ValueError) as exc:
                        if skip_corrupted:
                            continue
                        raise ValueError(
                            f"Corrupted trace record in {self.traces_path} at line {line_no}: {exc}"
                        ) from exc
            return traces

    def completed_keys(self) -> Set[Tuple[str, int]]:
        """Return set of already completed `(task_id, trial_idx)` pairs for checkpoint resume."""
        traces = self.load_traces(skip_corrupted=True)
        return {(t.task_id, t.trial_idx) for t in traces}

    def write_config_snapshot(
        self, snapshot: RunConfigSnapshot, *, overwrite: bool = False
    ) -> Path:
        """Persist `config_snapshot.json` atomically; preserves existing snapshot on resume."""
        payload = snapshot.model_dump_json(indent=2) + "\n"
        with self._lock:
            self.ensure_dir()
            if self.snapshot_path.is_file() and not overwrite:
                return self.snapshot_path
            tmp_path = self.snapshot_path.with_suffix(".json.tmp")
            with tmp_path.open("w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, self.snapshot_path)
            return self.snapshot_path

    def load_config_snapshot(self) -> Optional[RunConfigSnapshot]:
        """Read and validate `config_snapshot.json` if present."""
        with self._lock:
            if not self.snapshot_path.is_file():
                return None
            return RunConfigSnapshot.model_validate_json(
                self.snapshot_path.read_text(encoding="utf-8")
            )
