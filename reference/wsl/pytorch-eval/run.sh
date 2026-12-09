#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
dir=pytorch-eval
python="$dir/python.sh"

echo "Installing the CUDA packages into $dir/cuda-packages"
work/ap/venv/bin/python3 -m pip --disable-pip-version-check install \
  --no-index --no-deps --no-compile --only-binary=:all: --implementation cp --python-version 3.10 \
  --abi cp310 --platform linux_x86_64 --platform manylinux1_x86_64 --target "$dir/cuda-packages" "$dir"/wheels/*.whl
bash "$python" -c 'import torch, torchvision, mmcv; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(), torchvision.__version__, mmcv.__version__, (torch.ones(4, device="cuda") * 2).tolist())'
mkdir -p "$dir/full"
for scale in s m l; do
  pred="$dir/full/sddf-$scale-pytorch.jsonl.gz"
  if [[ ! -s "$pred" ]]; then
    bash "$python" "$dir/predict.py" "$scale" --output "$pred" 2>&1 | tee "$dir/full/sddf-$scale-pytorch.log"
  fi
done
bash "$python" work/ap/measure.py "$dir"/full/*.jsonl.gz --annotations downloads/ovcod/annotations/test.json --output "$dir/full/lvis.json" 2>&1 | tee "$dir/full/lvis.log"
