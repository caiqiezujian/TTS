#!/usr/bin/env bash
# Run on the Linux A800 host: bash scripts/setup_env.sh
set -euo pipefail
TTS_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
TTS_BOOTSTRAP_PYTHON="${TTS_BOOTSTRAP_PYTHON:-python3.12}"
TTS_VENV="${TTS_VENV:-${TTS_ROOT}/.venv}"
if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
  echo 'The pinned GPU environment targets Linux x86_64.' >&2
  exit 1
fi
"${TTS_BOOTSTRAP_PYTHON}" -c 'import sys, platform; assert sys.version_info[:2] == (3,12), "Python 3.12 is required"; libc, version = platform.libc_ver(); assert libc == "glibc" and tuple(map(int, version.split(".")[:2])) >= (2,31), "vLLM 0.18.0 prebuilt wheel requires glibc >= 2.31"'
command -v nvidia-smi >/dev/null || { echo 'nvidia-smi is required on the GPU host.' >&2; exit 1; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
if [[ ! -d "${TTS_VENV}" ]]; then
  "${TTS_BOOTSTRAP_PYTHON}" -m venv "${TTS_VENV}"
fi
"${TTS_VENV}/bin/python" -c 'import sys; assert sys.prefix != sys.base_prefix, "Refusing non-venv install"; assert sys.version_info[:2] == (3,12)'
"${TTS_VENV}/bin/python" -m pip install --upgrade 'pip>=25.1' 'setuptools>=77.0.3,<81' wheel
"${TTS_VENV}/bin/python" -m pip install --only-binary=vllm,vllm-omni -r "${TTS_ROOT}/requirements-gpu.txt"
"${TTS_VENV}/bin/python" -m pip check
"${TTS_VENV}/bin/python" - <<'PY'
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
"${TTS_VENV}/bin/python" -m pip freeze > "${TTS_VENV}/installed-lock.txt"
printf 'Environment ready. Activate it with: source %q/bin/activate\n' "${TTS_VENV}"
