#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

image=openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8
revision=eaaf9335d79abbe237350cc5f1c23d08188e3d80

if [[ $(uname -m) != x86_64 ]]; then
  echo "Run this on an x86-64 Linux or WSL 2 development machine." >&2
  exit 1
fi
if ! docker info >/dev/null; then
  echo "Start Docker and check the current user's access. See docs/build.md." >&2
  exit 1
fi
mkdir -p build
exec 9>build/.sddf.lock
if ! flock -n 9; then
  echo "Another setup or build is using this checkout." >&2
  exit 1
fi

if ! docker image inspect "$image" >/dev/null 2>&1; then
  if ! docker pull "$image"; then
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

if [[ ! -e .export-env/pyvenv.cfg ]] || ! sha256sum --check --status .export-env/requirements.sha256 2>/dev/null; then
  mkdir -p downloads/wheels
  docker run --rm --pull=never --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "$PWD:/workspace" -w /workspace --entrypoint bash "$image" -euc '
python=.export-env/bin/python
python3.10 -m venv .export-env
shopt -s nullglob
"$python" -m pip install --no-cache-dir --timeout 60 \
  -r recipes/requirements-export.txt downloads/wheels/*.whl
# MMYOLO 0.6.0 excludes the MMCV 2.1.0 wheel through a strict version check.
sed -i "s/mmcv_version < digit_version(mmcv_maximum_version)/mmcv_version <= digit_version(mmcv_maximum_version)/" \
  .export-env/lib/python3.10/site-packages/mmyolo/__init__.py
"$python" -c "import torch, cv2, mmcv.ops, mmyolo, onnx, onnxruntime, transformers"
sha256sum recipes/prepare.sh recipes/requirements-export.txt > .export-env/requirements.sha256
'
fi
printf 'Ready: %s, .export-env and SDDF upstream %s\n' "$image" "$revision"
