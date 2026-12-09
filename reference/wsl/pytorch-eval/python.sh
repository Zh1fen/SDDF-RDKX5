
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONHOME="$PWD/pytorch-eval/python-runtime/usr"
export LD_LIBRARY_PATH="$PYTHONHOME/lib/x86_64-linux-gnu:/usr/lib/wsl/lib"
export PYTHONPATH="$PWD/pytorch-eval/cuda-packages:$PWD/.export-env/lib/python3.10/site-packages"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export ALBUMENTATIONS_DISABLE_VERSION_CHECK=1 NO_ALBUMENTATIONS_UPDATE=1
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 NVIDIA_TF32_OVERRIDE=0
exec "$PYTHONHOME/bin/python3.10" "$@"

