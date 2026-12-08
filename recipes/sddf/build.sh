#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

case ${1:-s} in
  s|m|l) scales=("${1:-s}") ;;
  all) scales=(s m l) ;;
  *) echo "Usage: $0 [s|m|l|all]" >&2; exit 2 ;;
esac
image=openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8
mkdir -p build
exec 9>build/.sddf.lock
if ! flock -n 9; then
  echo "Another setup or build is using this checkout." >&2
  exit 1
fi
if ! docker image inspect "$image" >/dev/null 2>&1 ||
   [[ ! -f repo/configs/sddf/sddf_yolov8_s_ovcod_d.py || ! -f .export-env/pyvenv.cfg ]] ||
   ! sha256sum --check --status .export-env/requirements.sha256 2>/dev/null; then
  echo "Run bash recipes/prepare.sh to pull the official image and prepare the export environment." >&2
  exit 1
fi

for scale in "${scales[@]}"; do
  bash recipes/fetch_assets.sh "$scale"
  output="build/sddf-$scale"
  mkdir -p "$output"

  docker_options=(--rm --pull=never --network none --shm-size=2g
    -v "$PWD:/workspace" -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=2 -e MKL_NUM_THREADS=2)
  {
  docker run "${docker_options[@]}" \
    --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 \
    -w /workspace -e SDDF_SCALE="$scale" -e SDDF_PRECISE=1 -e PYTHONPATH=/workspace/deploy \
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
'
  # The vendor compiler includes dependencies in its root user's Python environment.
  docker run "${docker_options[@]}" -w "/workspace/$output" \
    -e SDDF_SCALE="$scale" -e SDDF_OWNER="$(id -u):$(id -g)" \
    --entrypoint bash "$image" -euc '
return_output_ownership() { chown -hR -- "$SDDF_OWNER" .; }
trap return_output_ownership EXIT
cp "/workspace/recipes/sddf/mapper-$SDDF_SCALE.yaml" mapper.yaml
hb_mapper makertbin --config mapper.yaml --model-type onnx
test -s "output/sddf-$SDDF_SCALE-sf-glu-bpu.bin"
'
  } 2>&1 | tee "$output/build.log"

  bin="$output/output/sddf-$scale-sf-glu-bpu.bin"
  sha256sum "$output/sddf-$scale-sf-glu-bpu.onnx" "$bin" > "$output/artifacts.sha256"
  printf 'BIN: %s\n' "$bin"
done
