#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

profile=
if [[ ${1:-} == --precision ]]; then
  profile=${2:-}
  case "$profile" in mixed|int8|int16|all) shift 2 ;; *) echo "Expected mixed, int8, int16 or all." >&2; exit 2 ;; esac
fi
if (( $# < 1 || $# > 3 )); then
  echo "Usage: $0 [--precision mixed|int8|int16|all] USER@RDK [s|m|l|all] [BOARD_HOME_SUBDIRECTORY]" >&2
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

# Keep the default single-size deployment mixed and the full release at nine BINs.
sizes=("$scale")
if [[ $scale == all ]]; then
  sizes=(s m l)
  profile=${profile:-all}
fi
profile=${profile:-mixed}
profiles=("$profile")
if [[ $profile == all ]]; then profiles=(mixed int8 int16); fi
built=()
packaged=()
manifests=()
for size in "${sizes[@]}"; do
  for precision in "${profiles[@]}"; do
    job="build/sddf-$size"
    suffix=sf-glu-bpu
    if [[ $precision != mixed ]]; then
      job="$job/$precision"
      suffix=$precision
    fi
    name="sddf-$size-$suffix.bin"
    built+=("$job/output/$name")
    packaged+=("models/$name")
    manifests+=("$job/artifacts.sha256")
  done
done

# Never mix a partial local build with precompiled release files.
models=("${packaged[@]}")
for source in "${built[@]}"; do
  if [[ -s $source ]]; then
    models=("${built[@]}")
    for manifest in "${manifests[@]}"; do
      sha256sum --check --status "$manifest" || {
        echo "Incomplete or stale build: $manifest. Rebuild the requested sizes and profiles together." >&2
        exit 1
      }
    done
    break
  fi
done

for source in "${models[@]}"; do
  if [[ ! -s "$source" ]]; then
    echo "Missing $source. Use the release ZIP with models, or run recipes/sddf/build.sh with the requested precision." >&2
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
