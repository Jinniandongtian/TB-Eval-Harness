"""Parser and loader for Terminal-Bench tasks (Harbor task.toml & Legacy v1 task.yaml)."""

from __future__ import annotations

import math
import re
import tomllib
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import yaml

from tb_eval.schemas import TaskSpec


class TaskLoadError(ValueError):
    """Raised when a Terminal-Bench task directory is malformed or incomplete."""


_MEMORY_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([kmgKMG]?)[iI]?[bB]?\s*$")


def _coerce_positive_int(value: Any, default: int, field_name: str, task_dir: Path) -> int:
    if value is None:
        return default
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise TaskLoadError(
            f"[{task_dir.name}] Invalid numeric value for '{field_name}': {value!r}"
        ) from exc
    if numeric <= 0 or math.isnan(numeric) or math.isinf(numeric):
        raise TaskLoadError(
            f"[{task_dir.name}] '{field_name}' must be > 0, got {value!r}"
        )
    return max(1, int(math.ceil(numeric)))


def _coerce_optional_positive_float(
    value: Any, field_name: str, task_dir: Path
) -> Optional[float]:
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise TaskLoadError(
            f"[{task_dir.name}] Invalid float value for '{field_name}': {value!r}"
        ) from exc
    if numeric <= 0 or math.isnan(numeric) or math.isinf(numeric):
        raise TaskLoadError(
            f"[{task_dir.name}] '{field_name}' must be > 0, got {value!r}"
        )
    return numeric


def _parse_memory_mb(value: Any, task_dir: Path) -> Optional[int]:
    """Parse integer MB or human strings like '2G', '2048M', '512m' into integer MB."""
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return _coerce_positive_int(value, 2048, "memory_mb", task_dir)
    if isinstance(value, str):
        match = _MEMORY_RE.match(value)
        if not match:
            raise TaskLoadError(
                f"[{task_dir.name}] Invalid memory specification: {value!r}"
            )
        amount = float(match.group(1))
        unit = match.group(2).lower()
        if unit == "g":
            mb = amount * 1024.0
        elif unit == "m" or unit == "":
            mb = amount
        elif unit == "k":
            mb = amount / 1024.0
        else:
            raise TaskLoadError(
                f"[{task_dir.name}] Unsupported memory unit in: {value!r}"
            )
        return _coerce_positive_int(mb, 2048, "memory", task_dir)
    raise TaskLoadError(f"[{task_dir.name}] Unsupported memory value type: {value!r}")


def _normalize_tags(raw_tags: Any) -> List[str]:
    if raw_tags is None:
        return []
    if isinstance(raw_tags, str):
        return [t.strip() for t in raw_tags.split(",") if t.strip()]
    if isinstance(raw_tags, list):
        return [str(t).strip() for t in raw_tags if str(t).strip()]
    return []


def _is_task_directory(path: Path) -> bool:
    return (
        path.is_dir()
        and any((path / marker).is_file() for marker in ("task.toml", "task.yaml", "task.yml"))
    )


class TaskLoader:
    """Loads and validates Terminal-Bench tasks in Harbor or Legacy v1 layout."""

    def __init__(
        self,
        default_timeout_sec: int = 300,
        default_verifier_timeout_sec: int = 180,
        default_build_timeout_sec: int = 600,
    ) -> None:
        self.default_timeout_sec = default_timeout_sec
        self.default_verifier_timeout_sec = default_verifier_timeout_sec
        self.default_build_timeout_sec = default_build_timeout_sec

    def load_task(self, task_dir: str | Path) -> TaskSpec:
        """Load and validate a single Terminal-Bench task directory."""
        root = Path(task_dir).expanduser().resolve()
        if not root.exists() or not root.is_dir():
            raise TaskLoadError(f"Task directory does not exist: {root}")

        task_toml = root / "task.toml"
        task_yaml = root / "task.yaml"
        task_yml = root / "task.yml"

        if task_toml.is_file():
            format_version, raw_cfg = "harbor", self._read_toml(task_toml)
        elif task_yaml.is_file():
            format_version, raw_cfg = "legacy_v1", self._read_yaml(task_yaml)
        elif task_yml.is_file():
            format_version, raw_cfg = "legacy_v1", self._read_yaml(task_yml)
        else:
            raise TaskLoadError(
                f"[{root.name}] Missing task config: expected 'task.toml' (Harbor) or 'task.yaml' (Legacy v1)"
            )

        instruction = self._load_instruction(root, raw_cfg, format_version)
        meta = self._extract_metadata(root, raw_cfg, format_version)
        dockerfile_path, build_context_dir = self._resolve_dockerfile(
            root, docker_image=meta["docker_image"]
        )
        solution_script_path, solution_dir = self._resolve_solution(root)
        tests_dir, test_script_path = self._resolve_tests(root)

        return TaskSpec(
            task_id=root.name,
            task_dir=str(root),
            instruction=instruction,
            dockerfile_path=dockerfile_path,
            solution_script_path=solution_script_path,
            tests_dir=tests_dir,
            timeout_sec=meta["timeout_sec"],
            difficulty=meta["difficulty"],
            category=meta["category"],
            build_context_dir=build_context_dir,
            solution_dir=solution_dir,
            test_script_path=test_script_path,
            verifier_timeout_sec=meta["verifier_timeout_sec"],
            build_timeout_sec=meta["build_timeout_sec"],
            docker_image=meta["docker_image"],
            cpus=meta["cpus"],
            memory_mb=meta["memory_mb"],
            tags=meta["tags"],
            format_version=format_version,
        )

    def load_tasks(
        self,
        tasks_dir: str | Path,
        *,
        task_ids: Optional[Sequence[str]] = None,
        difficulties: Optional[Sequence[str]] = None,
        categories: Optional[Sequence[str]] = None,
        strict: bool = True,
    ) -> List[TaskSpec]:
        """Discover and load tasks from either a parent directory or a single task directory."""
        root = Path(tasks_dir).expanduser().resolve()
        if not root.exists() or not root.is_dir():
            raise TaskLoadError(f"Tasks directory does not exist: {root}")

        if _is_task_directory(root):
            candidate_dirs = [root]
        else:
            candidate_dirs = sorted(
                child
                for child in root.iterdir()
                if child.is_dir()
                and not child.name.startswith(".")
                and child.name != "__pycache__"
            )

        requested_ids = set(task_ids) if task_ids else None
        if requested_ids is not None:
            candidate_dirs = [d for d in candidate_dirs if d.name in requested_ids]

        tasks: List[TaskSpec] = []
        errors: List[str] = []

        for candidate in candidate_dirs:
            if not _is_task_directory(candidate):
                # Skip non-task helper directories when scanning a parent folder
                # unless explicitly requested by task_id.
                if requested_ids is not None:
                    errors.append(
                        f"[{candidate.name}] Missing task.toml / task.yaml in requested task directory"
                    )
                continue
            try:
                tasks.append(self.load_task(candidate))
            except TaskLoadError as exc:
                if strict:
                    raise
                errors.append(str(exc))

        if requested_ids is not None:
            loaded_ids = {t.task_id for t in tasks}
            missing = sorted(requested_ids - loaded_ids)
            if missing:
                detail = f" (errors: {'; '.join(errors)})" if errors else ""
                raise TaskLoadError(
                    f"Requested task_id(s) not found in {root}: {', '.join(missing)}{detail}"
                )

        if difficulties:
            allowed_diff = {d.lower() for d in difficulties}
            tasks = [
                t for t in tasks if t.difficulty and t.difficulty.lower() in allowed_diff
            ]

        if categories:
            allowed_cat = {c.lower() for c in categories}
            tasks = [
                t for t in tasks if t.category and t.category.lower() in allowed_cat
            ]

        return tasks

    @staticmethod
    def _read_toml(path: Path) -> Dict[str, Any]:
        try:
            with path.open("rb") as fh:
                data = tomllib.load(fh)
        except (OSError, tomllib.TOMLDecodeError) as exc:
            raise TaskLoadError(f"[{path.parent.name}] Failed to parse {path.name}: {exc}") from exc
        if not isinstance(data, dict):
            raise TaskLoadError(f"[{path.parent.name}] {path.name} must parse to a table")
        return data

    @staticmethod
    def _read_yaml(path: Path) -> Dict[str, Any]:
        try:
            with path.open("r", encoding="utf-8") as fh:
                data = yaml.safe_load(fh)
        except (OSError, yaml.YAMLError) as exc:
            raise TaskLoadError(f"[{path.parent.name}] Failed to parse {path.name}: {exc}") from exc
        if data is None:
            return {}
        if not isinstance(data, dict):
            raise TaskLoadError(f"[{path.parent.name}] {path.name} must parse to a mapping")
        return data

    @staticmethod
    def _load_instruction(root: Path, raw_cfg: Dict[str, Any], format_version: str) -> str:
        instruction_md = root / "instruction.md"
        if instruction_md.is_file():
            text = instruction_md.read_text(encoding="utf-8").strip()
            if text:
                return text

        if format_version == "legacy_v1":
            inline = raw_cfg.get("instruction")
            if isinstance(inline, str) and inline.strip():
                return inline.strip()

        raise TaskLoadError(
            f"[{root.name}] Missing or empty task instruction (expected 'instruction.md')"
        )

    def _extract_metadata(
        self, root: Path, raw_cfg: Dict[str, Any], format_version: str
    ) -> Dict[str, Any]:
        if format_version == "harbor":
            meta_tbl = raw_cfg.get("metadata") if isinstance(raw_cfg.get("metadata"), dict) else {}
            agent_tbl = raw_cfg.get("agent") if isinstance(raw_cfg.get("agent"), dict) else {}
            verifier_tbl = (
                raw_cfg.get("verifier") if isinstance(raw_cfg.get("verifier"), dict) else {}
            )
            env_tbl = (
                raw_cfg.get("environment") if isinstance(raw_cfg.get("environment"), dict) else {}
            )

            difficulty = meta_tbl.get("difficulty") or raw_cfg.get("difficulty")
            category = meta_tbl.get("category") or raw_cfg.get("category")
            tags = _normalize_tags(meta_tbl.get("tags") or raw_cfg.get("tags"))

            timeout_raw = agent_tbl.get("timeout_sec", raw_cfg.get("timeout_sec"))
            verifier_timeout_raw = verifier_tbl.get(
                "timeout_sec", raw_cfg.get("verifier_timeout_sec")
            )
            build_timeout_raw = env_tbl.get(
                "build_timeout_sec", raw_cfg.get("build_timeout_sec")
            )
            cpus_raw = env_tbl.get("cpus")
            mem_raw = (
                env_tbl.get("memory_mb")
                if env_tbl.get("memory_mb") is not None
                else env_tbl.get("memory")
            )
            docker_image = env_tbl.get("docker_image")
        else:
            difficulty = raw_cfg.get("difficulty")
            category = raw_cfg.get("category")
            tags = _normalize_tags(raw_cfg.get("tags"))

            timeout_raw = raw_cfg.get(
                "max_agent_timeout_sec", raw_cfg.get("timeout_sec")
            )
            verifier_timeout_raw = raw_cfg.get(
                "max_test_timeout_sec", raw_cfg.get("verifier_timeout_sec")
            )
            build_timeout_raw = raw_cfg.get("build_timeout_sec")
            cpus_raw = raw_cfg.get("cpus")
            mem_raw = raw_cfg.get("memory_mb") or raw_cfg.get("memory")
            docker_image = raw_cfg.get("docker_image")

        return {
            "difficulty": str(difficulty) if difficulty is not None else None,
            "category": str(category) if category is not None else None,
            "tags": tags,
            "timeout_sec": _coerce_positive_int(
                timeout_raw, self.default_timeout_sec, "timeout_sec", root
            ),
            "verifier_timeout_sec": _coerce_positive_int(
                verifier_timeout_raw,
                self.default_verifier_timeout_sec,
                "verifier_timeout_sec",
                root,
            ),
            "build_timeout_sec": _coerce_positive_int(
                build_timeout_raw,
                self.default_build_timeout_sec,
                "build_timeout_sec",
                root,
            ),
            "cpus": _coerce_optional_positive_float(cpus_raw, "cpus", root),
            "memory_mb": _parse_memory_mb(mem_raw, root),
            "docker_image": str(docker_image).strip() if docker_image else None,
        }

    @staticmethod
    def _resolve_dockerfile(
        root: Path, *, docker_image: Optional[str]
    ) -> Tuple[str, Optional[str]]:
        harbor_dockerfile = root / "environment" / "Dockerfile"
        if harbor_dockerfile.is_file():
            return str(harbor_dockerfile), str(root / "environment")

        legacy_dockerfile = root / "Dockerfile"
        if legacy_dockerfile.is_file():
            return str(legacy_dockerfile), str(root)

        if docker_image:
            return "", None

        raise TaskLoadError(
            f"[{root.name}] Missing Dockerfile (checked 'environment/Dockerfile' and 'Dockerfile') "
            "and no 'environment.docker_image' configured"
        )

    @staticmethod
    def _resolve_solution(root: Path) -> Tuple[Optional[str], Optional[str]]:
        harbor_solve = root / "solution" / "solve.sh"
        if harbor_solve.is_file():
            return str(harbor_solve), str(root / "solution")

        legacy_solve = root / "solution.sh"
        if legacy_solve.is_file():
            return str(legacy_solve), None

        return None, None

    @staticmethod
    def _resolve_tests(root: Path) -> Tuple[str, Optional[str]]:
        tests_dir = root / "tests"
        if not tests_dir.is_dir():
            raise TaskLoadError(f"[{root.name}] Missing 'tests/' directory")

        harbor_test_sh = tests_dir / "test.sh"
        if harbor_test_sh.is_file():
            return str(tests_dir), str(harbor_test_sh)

        legacy_run_tests = root / "run-tests.sh"
        if legacy_run_tests.is_file():
            return str(tests_dir), str(legacy_run_tests)

        py_tests = list(tests_dir.glob("test_*.py")) + list(tests_dir.glob("*_test.py"))
        if py_tests:
            return str(tests_dir), None

        raise TaskLoadError(
            f"[{root.name}] 'tests/' directory has no 'test.sh', root 'run-tests.sh', or pytest files"
        )


def load_task(task_dir: str | Path) -> TaskSpec:
    """Convenience helper to load a single Terminal-Bench task."""
    return TaskLoader().load_task(task_dir)


def load_tasks(
    tasks_dir: str | Path,
    *,
    task_ids: Optional[Iterable[str]] = None,
    difficulties: Optional[Iterable[str]] = None,
    categories: Optional[Iterable[str]] = None,
    strict: bool = True,
) -> List[TaskSpec]:
    """Convenience helper to discover and load multiple Terminal-Bench tasks."""
    return TaskLoader().load_tasks(
        tasks_dir,
        task_ids=list(task_ids) if task_ids is not None else None,
        difficulties=list(difficulties) if difficulties is not None else None,
        categories=list(categories) if categories is not None else None,
        strict=strict,
    )
