#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCALE="${1:-s120}"
INPUT="$ROOT/datasets/scales/$SCALE"
OUT="$ROOT/outputs/gb10-qwen3-$SCALE"
export HF_HOME="$ROOT/.cache/huggingface"
export MPLCONFIGDIR="$ROOT/.cache/matplotlib"
export XDG_CACHE_HOME="$ROOT/.cache/xdg"

if [[ ! -d "$INPUT" ]]; then
  echo "Dataset scale not found: $INPUT" >&2
  echo "Run: make data-setup && make data-scales" >&2
  exit 1
fi

case "$SCALE" in
  s120)
    DEFAULT_LAYER_STRIDE=1
    DEFAULT_OUTPUT_TOP_K=8
    AGGREGATE_EXTRA=()
    ;;
  s1k)
    DEFAULT_LAYER_STRIDE=2
    DEFAULT_OUTPUT_TOP_K=4
    AGGREGATE_EXTRA=()
    ;;
  *)
    DEFAULT_LAYER_STRIDE=4
    DEFAULT_OUTPUT_TOP_K=1
    AGGREGATE_EXTRA=(--no-route-csv)
    ;;
esac

mkdir -p "$OUT" "$HF_HOME" "$MPLCONFIGDIR" "$XDG_CACHE_HOME"

"$ROOT/.venv-gpu/bin/python" -m moe_viz.transformers_collect \
  --model Qwen/Qwen3-30B-A3B-Instruct-2507 \
  --input "$INPUT" \
  --output "$OUT/trace.jsonl.gz" \
  --cache-dir "$HF_HOME" \
  --dtype bf16 \
  --max-tokens "${MAX_TOKENS:-256}" \
  --generate-tokens "${GENERATE_TOKENS:-0}" \
  --layer-stride "${LAYER_STRIDE:-$DEFAULT_LAYER_STRIDE}" \
  --output-top-k "${OUTPUT_TOP_K:-$DEFAULT_OUTPUT_TOP_K}" \
  --chat-template

"$ROOT/.venv-gpu/bin/python" -m moe_viz.aggregate \
  --trace "$OUT/trace.jsonl.gz" \
  --output "$OUT" \
  "${AGGREGATE_EXTRA[@]}"

"$ROOT/.venv-gpu/bin/python" -m moe_viz.report --output "$OUT"
