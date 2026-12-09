#!/usr/bin/env bash
set -euo pipefail

project=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$project"
image=openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8
profile=${1:-precise}
case "$profile" in
    precise) suffix=-convsum-precise; flag=SDDF_PRECISE=1 ;;
    fast) suffix=-convsum; flag=SDDF_CONV_SUM=1 ;;
    *) echo "Expected precise or fast." >&2; exit 2 ;;
esac

mkdir -p "accelerated/visual-head$suffix" "accelerated/full$suffix"
docker_options=(--rm --pull=never --network none --cpus=6
    -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4 -e MKL_NUM_THREADS=4
    -v "$project:/workspace")
for script in export_classifier export_visual_head export_full; do
    args=()
    if [ "$script" = export_classifier ]; then
        args=(--export-only)
    fi
    docker run "${docker_options[@]}" -e "$flag" -e PYTHONPATH=/workspace/deploy \
        -w /workspace --entrypoint /workspace/.export-env/bin/python \
        "$image" accelerated/"$script".py "${args[@]}"
done

build="accelerated/full$suffix"
docker run "${docker_options[@]}" --shm-size=2g -w "/workspace/$build" \
    --entrypoint hb_mapper "$image" makertbin --config mapper.yaml --model-type onnx \
    2>&1 | tee "$build/compile.log"
sha256sum "$build/output/sddf-s-full.bin"
