"""Unit tests for Terminal-Bench TaskLoader (Harbor task.toml & Legacy v1 task.yaml)."""

from __future__ import annotations

from pathlib import Path

import pytest

from tb_eval.task_loader import TaskLoadError, TaskLoader, load_task, load_tasks


def _create_harbor_task(
    base_dir: Path,
    task_id: str = "harbor-demo",
    *,
    difficulty: str = "medium",
    category: str = "debugging",
    include_solution: bool = True,
    include_test_sh: bool = True,
    memory_field: str = 'memory = "2G"',
) -> Path:
    task_dir = base_dir / task_id
    (task_dir / "environment").mkdir(parents=True)
    (task_dir / "tests").mkdir(parents=True)

    (task_dir / "task.toml").write_text(
        f"""
version = "1.0"

[metadata]
difficulty = "{difficulty}"
category = "{category}"
tags = ["python", "cli"]

[agent]
timeout_sec = 420.5

[verifier]
timeout_sec = 90

[environment]
build_timeout_sec = 500
cpus = 2
{memory_field}
""".strip(),
        encoding="utf-8",
    )
    (task_dir / "instruction.md").write_text("Fix the broken script in /app.\n", encoding="utf-8")
    (task_dir / "environment" / "Dockerfile").write_text("FROM python:3.12-slim\n", encoding="utf-8")

    if include_solution:
        (task_dir / "solution").mkdir()
        (task_dir / "solution" / "solve.sh").write_text("#!/bin/bash\necho ok\n", encoding="utf-8")

    if include_test_sh:
        (task_dir / "tests" / "test.sh").write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    (task_dir / "tests" / "test_outputs.py").write_text("def test_ok(): assert True\n", encoding="utf-8")
    return task_dir


def _create_legacy_task(base_dir: Path, task_id: str = "legacy-demo") -> Path:
    task_dir = base_dir / task_id
    (task_dir / "tests").mkdir(parents=True)

    (task_dir / "task.yaml").write_text(
        """
instruction: |
  Repair the nginx configuration file.
difficulty: hard
category: system-admin
tags:
  - linux
  - nginx
max_agent_timeout_sec: 600
max_test_timeout_sec: 120
""".strip(),
        encoding="utf-8",
    )
    (task_dir / "Dockerfile").write_text("FROM ubuntu:24.04\n", encoding="utf-8")
    (task_dir / "solution.sh").write_text("#!/bin/bash\necho fixed\n", encoding="utf-8")
    (task_dir / "run-tests.sh").write_text("#!/bin/bash\npytest /tests/test_outputs.py\n", encoding="utf-8")
    (task_dir / "tests" / "test_outputs.py").write_text("def test_ok(): assert True\n", encoding="utf-8")
    return task_dir


def test_load_harbor_task_parses_all_fields(tmp_path: Path) -> None:
    task_dir = _create_harbor_task(tmp_path)
    spec = load_task(task_dir)

    assert spec.task_id == "harbor-demo"
    assert spec.format_version == "harbor"
    assert spec.instruction == "Fix the broken script in /app."
    assert spec.difficulty == "medium"
    assert spec.category == "debugging"
    assert spec.tags == ["python", "cli"]
    assert spec.timeout_sec == 421  # ceil(420.5)
    assert spec.verifier_timeout_sec == 90
    assert spec.build_timeout_sec == 500
    assert spec.cpus == 2.0
    assert spec.memory_mb == 2048
    assert Path(spec.dockerfile_path) == (task_dir / "environment" / "Dockerfile").resolve()
    assert Path(spec.build_context_dir or "") == (task_dir / "environment").resolve()
    assert Path(spec.solution_script_path or "") == (task_dir / "solution" / "solve.sh").resolve()
    assert Path(spec.solution_dir or "") == (task_dir / "solution").resolve()
    assert Path(spec.test_script_path or "") == (task_dir / "tests" / "test.sh").resolve()


def test_load_legacy_v1_task_yaml(tmp_path: Path) -> None:
    task_dir = _create_legacy_task(tmp_path)
    spec = load_task(task_dir)

    assert spec.task_id == "legacy-demo"
    assert spec.format_version == "legacy_v1"
    assert spec.instruction == "Repair the nginx configuration file."
    assert spec.difficulty == "hard"
    assert spec.category == "system-admin"
    assert spec.timeout_sec == 600
    assert spec.verifier_timeout_sec == 120
    assert Path(spec.dockerfile_path) == (task_dir / "Dockerfile").resolve()
    assert Path(spec.build_context_dir or "") == task_dir.resolve()
    assert Path(spec.solution_script_path or "") == (task_dir / "solution.sh").resolve()
    assert spec.solution_dir is None
    assert Path(spec.test_script_path or "") == (task_dir / "run-tests.sh").resolve()


def test_load_holdout_task_without_solution_and_without_test_sh(tmp_path: Path) -> None:
    task_dir = _create_harbor_task(
        tmp_path, "holdout-task", include_solution=False, include_test_sh=False
    )
    spec = load_task(task_dir)

    assert spec.solution_script_path is None
    assert spec.solution_dir is None
    assert spec.test_script_path is None  # Verifier falls back to pytest test_outputs.py


def test_load_prebuilt_image_task_without_dockerfile(tmp_path: Path) -> None:
    task_dir = tmp_path / "prebuilt-task"
    (task_dir / "tests").mkdir(parents=True)
    (task_dir / "task.toml").write_text(
        '[environment]\ndocker_image = "python:3.12-slim"\n',
        encoding="utf-8",
    )
    (task_dir / "instruction.md").write_text("Do work.\n", encoding="utf-8")
    (task_dir / "tests" / "test_outputs.py").write_text("def test_a(): pass\n", encoding="utf-8")

    spec = load_task(task_dir)
    assert spec.docker_image == "python:3.12-slim"
    assert spec.dockerfile_path == ""
    assert spec.build_context_dir is None


def test_load_tasks_discovery_and_filtering(tmp_path: Path) -> None:
    _create_harbor_task(tmp_path, "task-a", difficulty="easy", category="git")
    _create_harbor_task(tmp_path, "task-b", difficulty="hard", category="networking")
    _create_legacy_task(tmp_path, "task-c")
    # Non-task directory should be ignored during directory scan.
    (tmp_path / "notes").mkdir()

    all_tasks = load_tasks(tmp_path)
    assert [t.task_id for t in all_tasks] == ["task-a", "task-b", "task-c"]

    filtered = load_tasks(tmp_path, difficulties=["HARD"], categories=["system-admin"])
    assert [t.task_id for t in filtered] == ["task-c"]

    by_id = load_tasks(tmp_path, task_ids=["task-b"])
    assert [t.task_id for t in by_id] == ["task-b"]

    # Passing a single task directory directly also works.
    single = load_tasks(tmp_path / "task-a")
    assert [t.task_id for t in single] == ["task-a"]


def test_load_tasks_errors_on_missing_requested_id_or_bad_structure(tmp_path: Path) -> None:
    _create_harbor_task(tmp_path, "task-a")

    with pytest.raises(TaskLoadError, match="missing-id"):
        load_tasks(tmp_path, task_ids=["missing-id"])

    # Missing config file
    bad_dir = tmp_path / "broken-no-cfg"
    bad_dir.mkdir()
    with pytest.raises(TaskLoadError, match="Missing task config"):
        load_task(bad_dir)

    # Missing instruction.md
    no_inst = tmp_path / "broken-no-inst"
    (no_inst / "environment").mkdir(parents=True)
    (no_inst / "tests").mkdir(parents=True)
    (no_inst / "task.toml").write_text('version = "1.0"\n', encoding="utf-8")
    (no_inst / "environment" / "Dockerfile").write_text("FROM alpine\n", encoding="utf-8")
    (no_inst / "tests" / "test_outputs.py").write_text("def test_x(): pass\n", encoding="utf-8")
    with pytest.raises(TaskLoadError, match="instruction"):
        load_task(no_inst)

    # Missing tests/ directory
    no_tests = tmp_path / "broken-no-tests"
    (no_tests / "environment").mkdir(parents=True)
    (no_tests / "task.toml").write_text('version = "1.0"\n', encoding="utf-8")
    (no_tests / "instruction.md").write_text("Hello\n", encoding="utf-8")
    (no_tests / "environment" / "Dockerfile").write_text("FROM alpine\n", encoding="utf-8")
    with pytest.raises(TaskLoadError, match="tests/"):
        load_task(no_tests)


def test_bundled_sample_tasks_load_cleanly() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    sample_dir = repo_root / "data" / "tasks"
    tasks = TaskLoader().load_tasks(sample_dir)
    ids = {t.task_id for t in tasks}
    assert {"sample-fix-json", "sample-log-summary"}.issubset(ids)
    for task in tasks:
        assert task.solution_script_path is not None
        assert Path(task.solution_script_path).is_file()
        assert Path(task.dockerfile_path).is_file()
