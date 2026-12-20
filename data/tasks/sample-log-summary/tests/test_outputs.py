"""Deterministic state verification for sample-log-summary."""

import json
from pathlib import Path


def test_summary_json() -> None:
    out = Path("/app/summary.json")
    assert out.is_file(), "/app/summary.json was not created"
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data == {
        "total_lines": 7,
        "error_count": 3,
        "warn_count": 2,
    }


if __name__ == "__main__":
    test_summary_json()
    print("PASSED: test_summary_json")
