#!/usr/bin/env bash
set -euo pipefail

if (( $# < 2 || $# > 3 )); then
  echo "Usage: $0 MODEL.bin IMAGE.jpg [OUTPUT_DIR]" >&2
  exit 2
fi
root=$(cd "$(dirname "$0")/.." && pwd)
model=$(realpath "$1")
image=$(realpath "$2")
output=${3:-results/board-benchmark}
if [[ ! -s $model || ! -s $image ]]; then
  echo "Pass an existing model BIN and a readable input image." >&2
  exit 2
fi
if ! command -v hrt_model_exec >/dev/null; then
  echo "Run this on an RDK X5 with hrt_model_exec installed." >&2
  exit 1
fi

mkdir -p "$output"
PYTHONPATH="$root/deploy" python3 - "$image" "$output/input-nv12.bin" <<'PY'
import sys

import cv2

from vision_io import nv12, preprocess

image = cv2.imread(sys.argv[1], cv2.IMREAD_COLOR)
if image is None:
    raise SystemExit(f"Could not read {sys.argv[1]}")
padded, _ = preprocess(image)
nv12(padded).tofile(sys.argv[2])
PY
sha256sum "$model" "$image" "$output/input-nv12.bin" > "$output/inputs.sha256"

status=0
for workers in 1 8; do
  prefix="$output/workers-$workers"
  args=(--model_file="$model" --input_file="$output/input-nv12.bin" --thread_num="$workers")
  if hrt_model_exec perf "${args[@]}" --frame_count=8 > "$prefix-warmup.log" 2>&1 &&
     hrt_model_exec perf "${args[@]}" --frame_count=200 > "$prefix.log" 2>&1 &&
     grep -Eq 'Frame +rate +is:' "$prefix.log"; then
    printf '\n%s worker(s)\n' "$workers"
    grep -E 'Average +latency +is:|Frame +rate +is:' "$prefix.log"
  else
    printf 'Test with %s worker(s) failed. Check %s-warmup.log and %s.log.\n' "$workers" "$prefix" "$prefix" >&2
    status=1
  fi
done
exit "$status"
