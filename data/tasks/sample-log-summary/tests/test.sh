#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier
if command -v pytest >/dev/null 2>&1; then
  pytest "${TEST_DIR:-/tests}/test_outputs.py" -rA
else
  python3 "${TEST_DIR:-/tests}/test_outputs.py"
fi

if [ $? -eq 0 ]; then
  echo 1 > /logs/verifier/reward.txt
else
  echo 0 > /logs/verifier/reward.txt
fi
