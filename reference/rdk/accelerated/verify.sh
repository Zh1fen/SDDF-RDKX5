#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
sha256sum --quiet -c transfer/test-images.sha256
export PYTHONPATH=deploy OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
exec python3 accelerated/run_sparse.py --model models/sddf-s-x5-full.bin --output results/x5-full-rerun.json "$@"
