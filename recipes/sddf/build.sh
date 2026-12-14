#!/usr/bin/env bash
set -euo pipefail
usage() {
  echo "Usage: $0 [s|m|l|all] [CHECKPOINT.pth] [--precision mixed|int8|int16|all]" >&2
  exit 2
}

precision=mixed
positional=()
while (( $# )); do
  case "$1" in
    --precision)
      (( $# >= 2 )) || usage
      precision=$2
      shift 2 ;;
    -*) usage ;;
    *) positional+=("$1"); shift ;;
  esac
done
case "$precision" in
  mixed|int8|int16) profiles=("$precision") ;;
  all) profiles=(mixed int8 int16) ;;
  *) usage ;;
esac
set -- "${positional[@]}"
(( $# <= 2 )) || usage
case ${1:-s} in
  s|m|l) scales=("${1:-s}") ;;
  all) scales=(s m l) ;;
  *) usage ;;
esac

checkpoint_options=()
checkpoint=
if (( $# == 2 )); then
  [[ $1 != all ]] || usage
  if [[ ! -f $2 || ! -r $2 || ! -s $2 ]]; then
    echo "Expected a readable checkpoint file: $2" >&2
    exit 2
  fi
  checkpoint=$(realpath -- "$2")
  checkpoint_options=(-v "$checkpoint:/tmp/sddf-checkpoint.pth:ro"
    -e SDDF_CHECKPOINT=/tmp/sddf-checkpoint.pth)
fi

cd "$(dirname "$0")/../.."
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
  SDDF_CHECKPOINT="$checkpoint" bash recipes/fetch_assets.sh "$scale"
  output="build/sddf-$scale"
  mkdir -p "$output"

  docker_options=(--rm --pull=never --network none --shm-size=2g
    -v "$PWD:/workspace" -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=2 -e MKL_NUM_THREADS=2)
  {
  docker run "${docker_options[@]}" "${checkpoint_options[@]}" \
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
  } 2>&1 | tee "$output/export.log"

  # Export once per scale. Keep each compiler's working files separate.
  onnx="$output/sddf-$scale-sf-glu-bpu.onnx"
  for profile in "${profiles[@]}"; do
    case "$profile" in
      mixed) job="$output"; suffix=sf-glu-bpu ;;
      *) job="$output/$profile"; suffix="$profile" ;;
    esac
    mkdir -p "$job"
    bin="$job/output/sddf-$scale-$suffix.bin"
    cat "$output/export.log" > "$job/build.log"
    # The vendor compiler uses its own Python environment.
    docker run "${docker_options[@]}" -w "/workspace/$job" \
      -e SDDF_SCALE="$scale" -e SDDF_PROFILE="$profile" -e SDDF_OWNER="$(id -u):$(id -g)" \
      --entrypoint bash "$image" -euc '
set -o pipefail
return_output_ownership() { chown -hR -- "$SDDF_OWNER" .; }
trap return_output_ownership EXIT
python3 /workspace/recipes/sddf/precision.py "$SDDF_SCALE" "$SDDF_PROFILE" > mapper.yaml
hb_mapper makertbin --config mapper.yaml --model-type onnx |& tee compile.log
python3 /workspace/recipes/sddf/inspect_graph.py compile.log > graph.json
cat graph.json
' 2>&1 | tee -a "$job/build.log"
    test -s "$bin"
    sha256sum "$onnx" "$bin" > "$job/artifacts.sha256"
    printf 'BIN: %s\n' "$bin"
  done
done
