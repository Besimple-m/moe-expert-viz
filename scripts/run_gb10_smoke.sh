#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$ROOT/outputs/gb10-qwen3"
export HF_HOME="$ROOT/.cache/huggingface"
export MPLCONFIGDIR="$ROOT/.cache/matplotlib"
export XDG_CACHE_HOME="$ROOT/.cache/xdg"

mkdir -p "$OUT" "$HF_HOME" "$MPLCONFIGDIR" "$XDG_CACHE_HOME"

"$ROOT/.venv-gpu/bin/python" -m moe_viz.transformers_collect \
  --model Qwen/Qwen3-30B-A3B-Instruct-2507 \
  --input "$ROOT/datasets/smoke.jsonl" \
  --output "$OUT/trace.jsonl.gz" \
  --cache-dir "$HF_HOME" \
  --dtype bf16 \
  --max-tokens 256 \
  --chat-template

"$ROOT/.venv-gpu/bin/python" -m moe_viz.aggregate \
  --trace "$OUT/trace.jsonl.gz" \
  --output "$OUT"

"$ROOT/.venv-gpu/bin/python" -m moe_viz.report --output "$OUT"
