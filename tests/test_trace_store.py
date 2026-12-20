"""Unit tests for TraceStore thread-safe JSONL persistence, resume index, and snapshots."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tb_eval.harness.trace_store import TraceStore, utc_now_iso
from tb_eval.schemas import OutcomeRecord, RunConfigSnapshot, SandboxConfig, TrialTrace


def _make_trace(run_id: str, task_id: str, trial_idx: int, resolved: bool = True) -> TrialTrace:
    return TrialTrace(
        run_id=run_id,
        task_id=task_id,
        trial_idx=trial_idx,
        agent_name="whitebox_bash",
        scaffold_version="v1",
        model_name="deepseek-chat",
        prompt_hash="deadbeef",
        outcome=OutcomeRecord(
            resolved=resolved,
            verifier_exit_code=0 if resolved else 1,
            verifier_stdout="ok" if resolved else "fail",
            termination_reason="agent_finish",
            reward=1.0 if resolved else 0.0,
        ),
        instruction="Do task",
        messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "Do task"}],
    )


def test_trace_store_concurrent_append_and_completed_keys(tmp_path: Path) -> None:
    store = TraceStore(runs_dir=tmp_path, run_id="run_concurrent")
    items = [(f"task-{i // 3}", i % 3) for i in range(18)]

    def _write(item: tuple[str, int]) -> None:
        task_id, trial_idx = item
        store.append_trace(_make_trace("run_concurrent", task_id, trial_idx))

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(_write, items))

    loaded = store.load_traces()
    assert len(loaded) == 18
    assert store.completed_keys() == set(items)


def test_trace_store_snapshot_preserves_original_on_resume(tmp_path: Path) -> None:
    store = TraceStore(runs_dir=tmp_path, run_id="run_snap")
    snap1 = RunConfigSnapshot(
        run_id="run_snap",
        created_at=utc_now_iso(),
        agent_name="whitebox_bash",
        scaffold_version="v1",
        model_name="deepseek-chat",
        model_id="deepseek-chat",
        temperature=0.0,
        system_prompt="Prompt A",
        prompt_hash="hash_a",
        max_steps=30,
        num_trials=2,
        concurrency=1,
        tasks_dir="/tmp/tasks",
        task_ids=["t1"],
        sandbox_config=SandboxConfig(),
        git_commit="abc123",
    )
    store.write_config_snapshot(snap1, overwrite=True)

    snap2 = snap1.model_copy(update={"prompt_hash": "hash_b", "system_prompt": "Prompt B"})
    # Resume mode (overwrite=False) must keep the original snapshot intact.
    store.write_config_snapshot(snap2, overwrite=False)

    restored = store.load_config_snapshot()
    assert restored is not None
    assert restored.prompt_hash == "hash_a"
    assert restored.system_prompt == "Prompt A"
    assert restored.git_commit == "abc123"


def test_trace_store_skips_corrupted_trailing_line_when_resuming(tmp_path: Path) -> None:
    store = TraceStore(runs_dir=tmp_path, run_id="run_crash")
    store.append_trace(_make_trace("run_crash", "task-1", 0))
    with store.traces_path.open("a", encoding="utf-8") as fh:
        fh.write('{"run_id": "run_crash", "broken_truncated_json\n')

    assert store.completed_keys() == {("task-1", 0)}
    assert len(store.load_traces(skip_corrupted=True)) == 1
