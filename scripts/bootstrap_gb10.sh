#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export HF_HOME="$ROOT/.cache/huggingface"
export PIP_CACHE_DIR="$ROOT/.cache/pip-gpu"
export XDG_CACHE_HOME="$ROOT/.cache/xdg"
export PYTHONNOUSERSITE=1

mkdir -p "$HF_HOME" "$PIP_CACHE_DIR" "$XDG_CACHE_HOME"

if [[ ! -x "$ROOT/.venv-gpu/bin/python" ]]; then
  python3 -m venv --system-site-packages "$ROOT/.venv-gpu"
fi

"$ROOT/.venv-gpu/bin/python" -m pip install \
  -r "$ROOT/requirements.txt" \
  -r "$ROOT/requirements-gpu.txt"
"$ROOT/.venv-gpu/bin/python" -m pip install -e "$ROOT" --no-deps

"$ROOT/.venv-gpu/bin/python" -c \
  "import platform, torch, transformers; assert torch.cuda.is_available(), 'CUDA unavailable'; print('arch=', platform.machine(), 'torch=', torch.__version__, 'cuda=', torch.version.cuda, 'transformers=', transformers.__version__)"

