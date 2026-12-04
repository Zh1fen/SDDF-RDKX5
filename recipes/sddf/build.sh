#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
scale=${1:-s}
case "$scale" in s|m|l) ;; *) echo "Usage: $0 [s|m|l]" >&2; exit 2 ;; esac
image=openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8
docker run --rm --pull=never --network none --shm-size=2g \
  -v "$PWD:/workspace" -w /workspace \
  -e SDDF_SCALE="$scale" -e SDDF_PRECISE=1 -e PYTHONPATH=/workspace/deploy \
  -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=2 -e MKL_NUM_THREADS=2 \
  -e NO_ALBUMENTATIONS_UPDATE=1 -e HF_HUB_OFFLINE=1 \
  --entrypoint bash "$image" -euc '
python=/workspace/.export-env/bin/python
mkdir -p accelerated/projection accelerated/visual-head-convsum-precise accelerated/full-convsum-precise
"$python" deploy/export_sddf.py
"$python" accelerated/export_projection.py
"$python" accelerated/export_classifier.py --export-only
"$python" accelerated/export_visual_head.py
"$python" accelerated/export_full.py
"$python" recipes/sddf/rewrite_peak.py --scale "$SDDF_SCALE"
cd "/workspace/build/sddf-$SDDF_SCALE"
cp "/workspace/recipes/sddf/mapper-$SDDF_SCALE.yaml" mapper.yaml
hb_mapper makertbin --config mapper.yaml --model-type onnx
test -s "output/sddf-$SDDF_SCALE-sf-glu-bpu.bin"
'
printf 'BIN: build/sddf-%s/output/sddf-%s-sf-glu-bpu.bin\n' "$scale" "$scale"
