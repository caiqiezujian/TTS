#!/usr/bin/env bash
# Run from the existing Linux TTS environment. All paths in YAML are relative to configs/.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
py="${TTS_PYTHON:-${VIRTUAL_ENV:-/data/yb/vens/qwen3-tts}/bin/python}"
cfg="${TEXTS_CONFIG:-configs/texts.yaml}"
mode="${1:-check}"
if [[ $# -gt 0 ]]; then shift; fi
if [[ ! -x "$py" ]]; then
  echo "Activate qwen3-tts or export TTS_PYTHON=/path/to/python" >&2
  exit 1
fi
case "$mode" in
  check) exec "$py" -u run.py --config "$cfg" --dry-run "$@" ;;
  listen)
    for style in spaced separated; do
      "$py" -u run.py --config "$cfg" --trial "$style" --gpus "${TRIAL_GPU:-0}" "$@"
    done ;;
  run) exec "$py" -u run.py --config "$cfg" "$@" ;;
  progress) exec "$py" -u -m tts_pipeline.progress --config "$cfg" --watch 10 "$@" ;;
  *) echo 'Usage: bash scripts/texts.sh {check|listen|run|progress} [options]' >&2; exit 2 ;;
esac
