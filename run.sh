#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${TTS_PYTHON:-$ROOT/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python environment missing: $PYTHON_BIN; run bash scripts/setup_env.sh first." >&2
  exit 1
fi
exec "$PYTHON_BIN" "$ROOT/run.py" --config "$ROOT/config.yaml" "$@"
