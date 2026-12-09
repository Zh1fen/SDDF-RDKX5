#!/usr/bin/env bash
set -euo pipefail

board=$(cd -- "$(dirname -- "$0")" && pwd -P)
cd "$board/../.."
results="$board/results"
mkdir -p "$results"
profiles=(mixed int8 int16)

case "${1:-help}" in
    speed)
        # The same previously prepared, real 640x640 NV12 image for every run.
        input=results/high-precision-benchmark/input-1.bin
        test "$(stat -c %s "$input")" -eq 614400
        sha256sum "$input" "$board"/models/bpu-{mixed,int8,int16}.bin > "$results/speed-inputs.sha256"
        for repeat in 1 2; do
            threads=(1 8)
            order=(mixed int8 int16)
            if [[ "$repeat" == 2 ]]; then
                threads=(8 1)
                order=(int16 int8 mixed)
            fi
            for count in "${threads[@]}"; do
                for profile in "${order[@]}"; do
                    prefix="$results/perf-$profile-t$count-r$repeat"
                    opts=(--model_file="$board/models/bpu-$profile.bin" --thread_num="$count" --input_file="$input")
                    printf '\n%s, %s threads, repetition %s\n' "$profile" "$count" "$repeat"
                    printf 'failed\n' > "$prefix.status"
                    if hrt_model_exec perf "${opts[@]}" --frame_count=8 > "$prefix.warmup.log" 2>&1 &&
                       hrt_model_exec perf "${opts[@]}" --frame_count=200 > "$prefix.log" 2>&1 &&
                       grep -Eq 'Frame +rate +is:' "$prefix.log"; then
                        printf 'ok\n' > "$prefix.status"
                        grep -E 'Average +latency +is:|Frame +rate +is:' "$prefix.log"
                    else
                        printf 'See %s.warmup.log and %s.log\n' "$prefix" "$prefix" >&2
                    fi
                done
            done
        done
        ;;
    accuracy|smoke)
        annotations=results/ap/test.json
        printf '%s  %s\n' 9f6bedd202c57f429d3ec22c0df85c6b3356aff45c8650c082cba3c97a89d555 "$annotations" | sha256sum -c -
        args=()
        destination="$results/predictions"
        if [[ "$1" == smoke ]]; then
            args=(--sample downloads/ovcod/deployment-sample.json)
            destination="$results/smoke"
        fi
        for profile in "${profiles[@]}"; do
            PYTHONPATH=deploy:accelerated OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 \
                python3 "$board/predict.py" "bpu-$profile" \
                --annotations "$annotations" --images results/ap/test \
                --output "$destination" "${args[@]}"
        done
        sha256sum "$board"/models/bpu-{mixed,int8,int16}.bin > "$destination/models.sha256"
        ;;
    *) printf 'Usage: %s {speed|smoke|accuracy}\n' "$0" ;;
esac
