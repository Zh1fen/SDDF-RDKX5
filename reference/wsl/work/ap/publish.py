"""Pair each quantized SDDF-S BIN with its matching source ONNX."""
import argparse
import json
from pathlib import Path

from measure import digest

parser = argparse.ArgumentParser()
parser.add_argument("lvis_summary", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--fp32-runtime", required=True)
args = parser.parse_args()
summary = json.loads(args.lvis_summary.read_text())
assert (summary["images"], summary["boxes"], summary["classes"]) == (4354, 5119, 87)
models = summary["models"]
artifacts = {
    "float-precise": "accelerated/full-convsum-precise/sddf-s-full.onnx",
    "float-fast": "accelerated/full-convsum/sddf-s-full.onnx",
    "bpu-precise": "accelerated/full-convsum-precise/output/sddf-s-full.bin",
    "bpu-fast": "accelerated/full-convsum/output/sddf-s-full.bin",
}
assert models.keys() == artifacts.keys()
for name, artifact in artifacts.items():
    model = models[name]
    model["model_sha256"] = digest(Path(artifact))
    model["model_runtime"] = args.fp32_runtime if name.startswith("float-") else "RDK X5 hbm_runtime 1.24.5"
    assert len(model["per_class"]) == 87

metrics = ("AP", "AP50", "AP75", "APs", "APm", "APl", "AP_base", "AP_novel")
summary["quantized_minus_fp32_percentage_points"] = {}
for variant in ("precise", "fast"):
    before = models["float-" + variant]
    after = models["bpu-" + variant]
    summary["quantized_minus_fp32_percentage_points"][variant] = {
        name: round(100 * (after[name] - before[name]), 4) for name in metrics
    }
assert all(0 <= model[key] <= 1 for model in models.values() for key in metrics)
summary["evaluation"]["dataset_source"] = "https://www.modelscope.cn/datasets/yifengzhan/OVCOD-D"
summary["evaluation"]["project_protocol"] = "https://github.com/Zh1fen/SDDF#training-and-evaluation"
args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
for name, model in models.items():
    print(name, " ".join(f"{key}={100*model[key]:.3f}" for key in metrics))
for variant, delta in summary["quantized_minus_fp32_percentage_points"].items():
    print(variant, " ".join(f"{key}={delta[key]:+.3f}" for key in metrics))
