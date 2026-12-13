#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if (( $# < 1 || $# > 3 )); then
  echo "Usage: $0 USER@RDK [s|m|l|all] [BOARD_HOME_SUBDIRECTORY]" >&2
  exit 2
fi
board=$1
scale=${2:-s}
directory=${3:-sddf-rdkx5}
case "$scale" in s|m|l|all) ;; *) echo "Invalid model size: $scale" >&2; exit 2 ;; esac
if [[ $board == -* || ! $directory =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
  echo "Use an SSH address or alias and a simple directory name under the board user's home." >&2
  exit 2
fi

models=()
if [[ $scale == all ]]; then
  for size in s m l; do
    models+=("models/sddf-$size-sf-glu-bpu.bin" "models/sddf-$size-int8.bin" "models/sddf-$size-int16.bin")
  done
else
  model="sddf-$scale-sf-glu-bpu.bin"
  source="build/sddf-$scale/output/$model"
  if [[ ! -s "$source" ]]; then
    source="models/$model"
  fi
  models+=("$source")
fi

for source in "${models[@]}"; do
  if [[ ! -s "$source" ]]; then
    echo "Missing $source. Use the release ZIP with models, or build and deploy one size." >&2
    exit 1
  fi
done

web_samples=()
for sample in web/sample.jpg web/samples/{butterfly,cat,lizard,seahorse}.jpg \
              web/clips/NOTICE.txt web/clips/{nightjar-nest,curlew,grasshopper,nightjar-roost}.{jpg,mp4}; do
  if [[ -f "$sample" ]]; then
    web_samples+=("$sample")
  fi
done

ssh "$board" "mkdir -p -- '$directory/models'"
tar -cf - deploy/*.py accelerated/*.py web/*.py web/app.js web/index.html web/labels.json \
  web/style.css web/sddf-web.service recipes/benchmark_board.sh "${web_samples[@]}" |
  ssh "$board" "tar -xf - -C '$directory'"
for source in "${models[@]}"; do
  model=${source##*/}
  scp "$source" "$board:$directory/models/$model.part"
  ssh "$board" "mv -f -- '$directory/models/$model.part' '$directory/models/$model'"
  printf 'Copied %s to %s:~/%s/models/\n' "$model" "$board" "$directory"
done
printf 'On the board run: cd ~/%s && python3 web/server.py\n' "$directory"
