#!/usr/bin/env bash
set -euo pipefail
export LD_LIBRARY_PATH=/usr/lib/wsl/lib OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 NVIDIA_TF32_OVERRIDE=0
export PYTHONPATH=deploy:accelerated
for attempt in $(seq 1 90); do
    if work/ap/venv/bin/python3 -c 'import cv2,onnxruntime,numpy; from importlib.metadata import version; version("nvidia-cudnn-cu12"); version("nvidia-cublas-cu12"); version("nvidia-nvjitlink-cu12")' 2>/dev/null; then
        break
    fi
    sleep 3
done
work/ap/venv/bin/python3 -c 'import cv2,onnxruntime,numpy; print("CUDA environment:", onnxruntime.__version__, cv2.__version__, numpy.__version__, flush=True)'
flags=(--cuda --threads 2 --annotations downloads/ovcod/annotations/test.json --images downloads/ovcod/images/test)
work/ap/venv/bin/python3 work/ap/predict.py float-precise float-fast "${flags[@]}" --sample downloads/ovcod/deployment-sample.json --output work/ap/float-cuda-smoke
docker run --rm --entrypoint /bin/bash -v /home/zhanyifeng/sddf-rdkx5:/workspace -w /workspace openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8 -lc '
OPENBLAS_NUM_THREADS=1 .export-env/bin/python work/ap/measure.py work/ap/float-cuda-smoke/float-precise.jsonl.gz work/ap/float-cuda-smoke/float-fast.jsonl.gz --annotations downloads/ovcod/annotations/test.json --sample downloads/ovcod/deployment-sample.json --output work/ap/float-cuda-smoke/lvis.json'
python3 - <<'PY'
import json
from pathlib import Path
root = Path("work/ap")
cpu = json.loads((root / "float-smoke/lvis.json").read_text())["models"]
gpu = json.loads((root / "float-cuda-smoke/lvis.json").read_text())["models"]
for model, metrics in gpu.items():
    for name in ("AP", "AP50", "AP75"):
        diff = 100 * (metrics[name] - cpu[model][name])
        assert abs(diff) <= 0.5, (model, name, diff)
        print(f"{model} {name} GPU vs CPU {diff:+.3f} points", flush=True)
PY
work/ap/venv/bin/python3 work/ap/predict.py float-precise float-fast "${flags[@]}" --output work/ap/float-cuda-full
