#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="$ROOT/models/DeepSeek-V2-Lite-Chat-Q2_K.gguf"
OUT="$ROOT/outputs/smoke"
export MPLCONFIGDIR="$ROOT/.cache/matplotlib"
export XDG_CACHE_HOME="$ROOT/.cache/xdg"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME"

if [[ ! -f "$MODEL" ]]; then
  echo "Model not found: $MODEL" >&2
  echo "Run: ./.venv/bin/python scripts/download_model.py" >&2
  exit 1
fi

mkdir -p "$OUT"
"$ROOT/build/moe-trace" \
  --model "$MODEL" \
  --input "$ROOT/datasets/smoke.jsonl" \
  --output "$OUT/trace.jsonl" \
  --threads 6 \
  --max-tokens 128

"$ROOT/.venv/bin/python" -m moe_viz.aggregate \
  --trace "$OUT/trace.jsonl" \
  --output "$OUT"

"$ROOT/.venv/bin/python" -m moe_viz.report --output "$OUT"
