#!/usr/bin/env bash
set -euo pipefail
caller_dir=$PWD
cd "$(dirname "$0")/../.."

if (( $# < 2 || $# > 3 )) || [[ $1 == -* ]]; then
  echo "Usage: $0 USER@RDK {s|m|l} [BIN]" >&2
  exit 2
fi
board=$1
scale=$2
case "$scale" in s|m|l) ;; *) echo "Invalid model size: $scale" >&2; exit 2 ;; esac

bin="build/sddf-$scale/output/sddf-$scale-sf-glu-bpu.bin"
if [[ ! -s "$bin" ]]; then
  bin="models/sddf-$scale-sf-glu-bpu.bin"
fi
if [[ -n ${3:-} ]]; then
  bin=$3
  if [[ $bin != /* && -f "$caller_dir/$bin" ]]; then
    bin="$caller_dir/$bin"
  fi
fi
image=openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8
if [[ ! -s "$bin" ]]; then
  echo "BIN not found: $bin. Build SDDF-$scale or specify an existing BIN." >&2
  exit 1
fi
if ! docker image inspect "$image" >/dev/null 2>&1 ||
   ! sha256sum --check --status .export-env/requirements.sha256 2>/dev/null; then
  echo "Run bash recipes/prepare.sh on the development machine." >&2
  exit 1
fi
if ! command -v rsync >/dev/null; then
  echo "Install rsync on the development machine. See docs/benchmark.md." >&2
  exit 1
fi

board_dir=sddf-rdkx5-eval
ssh "$board" "command -v rsync >/dev/null && command -v hrt_model_exec >/dev/null &&
  python3 -c 'import cv2, hbm_runtime' && mkdir -p '$board_dir/data'" || {
  echo "Check SSH and the RDK prerequisites in docs/benchmark.md." >&2
  exit 1
}
archive_args=()
if [[ -n ${SDDF_IMAGES_ZIP:-} ]]; then
  archive_args=(--archive "$SDDF_IMAGES_ZIP")
fi
mkdir -p downloads/ovcod
(
  flock 9
  bash recipes/fetch_assets.sh test-annotations
  python3 recipes/sddf/evaluate.py prepare "${archive_args[@]}"
) 9>downloads/ovcod/.evaluation.lock

mkdir -p "results/evaluation/$scale"
output=$(mktemp -d "results/evaluation/$scale/run-XXXXXXXX")
remote="$board_dir/$scale-${output##*/}"
printf 'Local results: %s\nBoard working directory: %s:~/%s\n' "$output" "$board" "$remote"
sha256sum "$bin" > "$output/model.sha256"
read -r bin_sha _ < "$output/model.sha256"

echo "Synchronizing the OVCOD-D test set to the board (about 1 GB on the first run)."
rsync -a --partial --checksum -- downloads/ovcod/annotations/test.json downloads/ovcod/images/test \
  "$board:$board_dir/data/"
ssh "$board" "mkdir -p '$remote'"
rsync -aR -- deploy/*.py accelerated/*.py recipes/benchmark_board.sh recipes/sddf/evaluate.py \
  "$board:$remote/"
rsync -a -- "$bin" "$board:$remote/model.bin"

ssh "$board" "flock '$board_dir/.benchmark.lock' bash -s -- '$remote' '$bin_sha'" <<'BOARD'
set -euo pipefail
cd "$1"
printf '%s  %s\n' "$2" model.bin | sha256sum --check -
dataset=../data
photo="$dataset/test/COD10K-CAM-3-Flying-53-Bird-3241.jpg"
mkdir -p results
for round in 1 2; do
  printf '\nBoard benchmark round %s/2\n' "$round"
  bash recipes/benchmark_board.sh model.bin "$photo" "results/speed/round-$round"
done
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python3 recipes/sddf/evaluate.py predict \
  model.bin "$dataset/test.json" "$dataset/test" results/predictions.jsonl.gz
BOARD

rsync -a -- "$board:$remote/results/" "$output/"
docker run --rm --pull=never --network none --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD:/workspace" -w /workspace --entrypoint /workspace/.export-env/bin/python "$image" \
  recipes/sddf/evaluate.py score downloads/ovcod/annotations/test.json "$output"
