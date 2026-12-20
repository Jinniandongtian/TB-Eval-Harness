#!/usr/bin/env bash
set -euo pipefail

python3 - <<'PY'
import json
from pathlib import Path

lines = [ln for ln in Path("/app/app.log").read_text(encoding="utf-8").splitlines() if ln.strip()]
summary = {
    "total_lines": len(lines),
    "error_count": sum("ERROR" in ln for ln in lines),
    "warn_count": sum("WARN" in ln for ln in lines),
}
Path("/app/summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
PY
