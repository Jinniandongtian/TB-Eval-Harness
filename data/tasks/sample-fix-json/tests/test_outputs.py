"""Deterministic state verification for sample-fix-json."""

import json
from pathlib import Path


def test_config_json_valid_and_updated() -> None:
    cfg_path = Path("/app/config.json")
    assert cfg_path.is_file(), "/app/config.json does not exist"
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert data["service"] == "billing-api"
    assert isinstance(data["port"], int) and not isinstance(data["port"], bool)
    assert data["port"] == 8080
    assert data["debug"] is False


if __name__ == "__main__":
    test_config_json_valid_and_updated()
    print("PASSED: test_config_json_valid_and_updated")
