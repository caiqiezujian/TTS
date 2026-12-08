#!/usr/bin/env bash
# Run inside the Linux A800 container after explicitly creating/activating a venv.
# This script installs dependencies; it never creates or rebuilds an environment.
set -euo pipefail
TTS_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
  echo 'The pinned GPU environment targets Linux x86_64.' >&2
  exit 1
fi
if [[ -n "${TTS_PYTHON:-}" ]]; then
  TTS_PYTHON_BIN="$TTS_PYTHON"
elif [[ -n "${TTS_VENV:-}" ]]; then
  TTS_PYTHON_BIN="$TTS_VENV/bin/python"
elif [[ -n "${VIRTUAL_ENV:-}" ]]; then
  TTS_PYTHON_BIN="$VIRTUAL_ENV/bin/python"
else
  echo 'Activate the prepared TTS venv, or set TTS_VENV / TTS_PYTHON. See the explicit Docker venv creation command in README.md.' >&2
  exit 1
fi
if [[ ! -x "$TTS_PYTHON_BIN" ]]; then
  echo "Prepared environment missing: $TTS_PYTHON_BIN; this script does not create environments." >&2
  exit 1
fi
"${TTS_PYTHON_BIN}" - <<'PY'
import sys, platform
assert sys.prefix != sys.base_prefix, 'Refusing base Python; activate the prepared TTS venv'
assert (3, 10) <= sys.version_info[:2] < (3, 14), 'Pinned vLLM/vLLM-Omni require Python >=3.10,<3.14'
libc, version = platform.libc_ver()
assert libc == 'glibc' and tuple(map(int, version.split('.')[:2])) >= (2, 31), 'vLLM 0.18.0 prebuilt wheel requires glibc >= 2.31'
print('Install interpreter:', sys.executable)
print('Install environment:', sys.prefix)
PY
TTS_ENV_PREFIX="$("${TTS_PYTHON_BIN}" -c 'import sys; print(sys.prefix)')"
command -v nvidia-smi >/dev/null || { echo 'nvidia-smi is required on the GPU host.' >&2; exit 1; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"${TTS_PYTHON_BIN}" -m pip install --upgrade 'pip>=25.1' 'setuptools>=77.0.3,<81' wheel
"${TTS_PYTHON_BIN}" -m pip install --only-binary=vllm,vllm-omni -r "${TTS_ROOT}/requirements-gpu.txt"
"${TTS_PYTHON_BIN}" -m pip check
"${TTS_PYTHON_BIN}" - <<'PY'
import importlib.metadata
import torch
for package in ('vllm', 'vllm-omni', 'transformers', 'torch'):
    print(f'{package}={importlib.metadata.version(package)}')
assert torch.cuda.is_available(), 'CUDA is unavailable; check NVIDIA driver compatibility with the installed wheel'
print('torch CUDA build:', torch.version.cuda)
print('visible GPUs:', torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i))
    # Also force a kernel launch: availability alone does not prove driver compatibility.
    print((torch.ones(1, device=f'cuda:{i}') + 1).item())
from vllm_omni import AsyncOmni
from vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_talker import Qwen3TTSTalkerForConditionalGeneration
assert callable(Qwen3TTSTalkerForConditionalGeneration.estimate_prompt_len_from_additional_information)
print('Qwen3-TTS pinned import/API checks passed. Run the project smoke test before an eight-GPU job.')
PY
"${TTS_PYTHON_BIN}" -m pip freeze > "${TTS_ENV_PREFIX}/installed-lock.txt"
printf 'Environment ready. Activate it with: source %q/bin/activate\n' "${TTS_ENV_PREFIX}"
