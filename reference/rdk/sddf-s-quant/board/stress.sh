#!/usr/bin/env bash
set -euo pipefail

board=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
project=$(cd -- "$board/../.." && pwd -P)
model="$board/models/bpu-mixed.bin"
input="$project/results/high-precision-benchmark/input-1.bin"

if [[ ! -s "$model" ]]; then
    printf 'Missing SDDF-S BIN: %s\n' "$model" >&2
    exit 1
fi
if [[ ! -f "$input" || "$(stat -c %s -- "$input")" != 614400 ]]; then
    printf 'Expected a 640x640 NV12 input: %s\n' "$input" >&2
    exit 1
fi
if ! command -v hrt_model_exec >/dev/null; then
    printf 'hrt_model_exec was not found in PATH\n' >&2
    exit 1
fi

trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP
printf 'SDDF-S mixed precision, 8 threads. Press Ctrl+C to stop.\n'
while true; do
    hrt_model_exec perf --model_file="$model" --input_file="$input" \
        --thread_num=8 --perf_time=5
done
