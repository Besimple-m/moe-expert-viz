#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export HF_HOME="$ROOT/.cache/huggingface"
export HF_DATASETS_CACHE="$ROOT/.cache/huggingface/datasets"
export PIP_CACHE_DIR="$ROOT/.cache/pip-data"
export XDG_CACHE_HOME="$ROOT/.cache/xdg"
export PYTHONNOUSERSITE=1

mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE" "$PIP_CACHE_DIR" "$XDG_CACHE_HOME"

if [[ ! -x "$ROOT/.venv-data/bin/python" ]]; then
  python3 -m venv --system-site-packages "$ROOT/.venv-data"
fi

"$ROOT/.venv-data/bin/python" -m pip install \
  -r "$ROOT/requirements.txt" \
  -r "$ROOT/requirements-data.txt"
"$ROOT/.venv-data/bin/python" -m pip install -e "$ROOT" --no-deps

