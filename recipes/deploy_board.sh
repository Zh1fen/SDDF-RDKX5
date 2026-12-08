#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if (( $# < 1 || $# > 3 )); then
  echo "Usage: $0 USER@RDK [s|m|l] [BOARD_HOME_SUBDIRECTORY]" >&2
  exit 2
fi
board=$1
scale=${2:-s}
directory=${3:-sddf-rdkx5}
case "$scale" in s|m|l) ;; *) echo "Invalid model size: $scale" >&2; exit 2 ;; esac
if [[ $board == -* || ! $directory =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
  echo "Use an SSH address or alias and a simple directory name under the board user's home." >&2
  exit 2
fi

model="sddf-$scale-sf-glu-bpu.bin"
source="build/sddf-$scale/output/$model"
if [[ ! -s "$source" ]]; then
  echo "Missing $source. Run bash recipes/sddf/build.sh $scale first." >&2
  exit 1
fi
ssh "$board" "mkdir -p -- '$directory/models'"
tar -cf - deploy/*.py accelerated/*.py web/*.py web/app.js web/index.html web/labels.json \
  web/style.css web/sddf-web.service recipes/benchmark_board.sh |
  ssh "$board" "tar -xf - -C '$directory'"
scp "$source" "$board:$directory/models/$model.part"
ssh "$board" "mv -f -- '$directory/models/$model.part' '$directory/models/$model'"
printf 'Copied %s to %s:~/%s/models/\n' "$model" "$board" "$directory"
printf 'On the board run: cd ~/%s && python3 web/server.py\n' "$directory"
