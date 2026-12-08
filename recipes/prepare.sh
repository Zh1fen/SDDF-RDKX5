#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

base=${SDDF_OPENEXPLORER_IMAGE:-openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8}
image=${SDDF_EXPORT_IMAGE:-sddf-rdkx5-export:oe1.2.8}
revision=eaaf9335d79abbe237350cc5f1c23d08188e3d80

if [[ $(uname -m) != x86_64 ]]; then
  echo "Run this on an x86-64 Linux or WSL 2 development machine." >&2
  exit 1
fi
if ! docker info >/dev/null; then
  echo "Start Docker and check the current user's access. See docs/build.md." >&2
  exit 1
fi
if ! docker image inspect "$base" >/dev/null 2>&1; then
  if ! docker pull "$base"; then
    echo "Download and load the official X5 CPU image as described in docs/build.md." >&2
    exit 1
  fi
fi

if [[ ! -e repo ]]; then
  checkout=$(mktemp -d .sddf-checkout.XXXXXX)
  trap 'rm -rf -- "$checkout"' EXIT
  git -C "$checkout" init -q
  git -C "$checkout" fetch --depth=1 https://github.com/Zh1fen/SDDF.git "$revision"
  git -C "$checkout" checkout --quiet --detach FETCH_HEAD
  mv -T -- "$checkout" repo
  trap - EXIT
fi
if [[ $(git -C repo rev-parse HEAD 2>/dev/null || true) != "$revision" ]] ||
   [[ -n $(git -C repo status --porcelain --untracked-files=no) ]]; then
  echo "Expected an unmodified SDDF checkout at $revision in repo/." >&2
  echo "Move your existing repo/ aside if you want this script to create a checked-out copy." >&2
  exit 1
fi

build_options=()
if [[ -n ${SDDF_DOCKER_BUILD_NETWORK:-} ]]; then
  build_options+=(--network "$SDDF_DOCKER_BUILD_NETWORK")
fi
if [[ -n ${SDDF_PYTORCH_INDEX_URL:-} ]]; then
  build_options+=(--build-arg "PYTORCH_INDEX_URL=$SDDF_PYTORCH_INDEX_URL")
fi
if [[ -n ${SDDF_MMCV_WHEEL_LINKS:-} ]]; then
  build_options+=(--build-arg "MMCV_WHEEL_LINKS=$SDDF_MMCV_WHEEL_LINKS")
fi
docker build "${build_options[@]}" --build-arg "OPENEXPLORER_IMAGE=$base" \
  -f recipes/docker/Dockerfile -t "$image" .
printf 'Ready: %s and SDDF upstream %s\n' "$image" "$revision"
