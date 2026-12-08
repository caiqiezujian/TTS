#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${TTS_PYTHON:-}" ]]; then
  PYTHON_BIN="$TTS_PYTHON"
elif [[ -n "${TTS_VENV:-}" ]]; then
  PYTHON_BIN="$TTS_VENV/bin/python"
elif [[ -n "${VIRTUAL_ENV:-}" ]]; then
  PYTHON_BIN="$VIRTUAL_ENV/bin/python"
else
  PYTHON_BIN="$ROOT/.venv/bin/python"
fi
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python environment missing: $PYTHON_BIN; set TTS_VENV or TTS_PYTHON, activate a prepared venv, or run bash scripts/setup_env.sh." >&2
  exit 1
fi
exec "$PYTHON_BIN" "$ROOT/run.py" --config "$ROOT/config.yaml" "$@"
