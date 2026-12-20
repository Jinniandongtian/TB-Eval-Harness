#!/usr/bin/env bash
set -euo pipefail

cat <<'EOF' > /app/config.json
{
  "service": "billing-api",
  "port": 8080,
  "debug": false
}
EOF
