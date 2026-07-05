#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export HF_HOME="$ROOT/.cache/huggingface"
export HF_DATASETS_CACHE="$ROOT/.cache/huggingface/datasets"
export XDG_CACHE_HOME="$ROOT/.cache/xdg"

"$ROOT/.venv-data/bin/python" -m moe_viz.dataset_sampler \
  --config "$ROOT/configs/datasets.json" \
  --output "$ROOT/datasets/scales" \
  --cache-dir "$HF_DATASETS_CACHE" \
  --scan-limit-per-source "${SCAN_LIMIT_PER_SOURCE:-100000}" \
  --shard-size "${SHARD_SIZE:-1000}" \
  --oversample "${OVERSAMPLE:-2.0}"

