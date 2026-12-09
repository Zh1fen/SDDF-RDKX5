"""Run the SDDF-S acceleration variants on the OVCOD-D sample."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from dynamic_head import DynamicLevel, normalize
from run_batch import BoardGraph
from vision_io import STRIDES, decode, integral, preprocess, sigmoid

ROOT = Path(__file__).resolve().parents[1]


def fuse_prototypes(similarity, global_sim, level, kernel=None):
    count, prototypes = level.mask.shape
    similarity = np.ascontiguousarray(similarity.reshape(-1, count, prototypes))
    global_sim = global_sim.reshape(count, prototypes)
    if kernel is not None:
        return kernel(similarity, global_sim, level)
    logits = np.empty(similarity.shape[:2], dtype=np.float32)
    for start in range(0, len(similarity), 256):
        sim = similarity[start:start + 256]
        attention = (sim - global_sim) * level.tau
        attention[:, ~level.mask] = -np.inf
        attention -= attention.max(axis=-1, keepdims=True)
        np.exp(attention, out=attention)
        attention /= attention.sum(axis=-1, keepdims=True)
        projected = np.einsum("nck,ckl->ncl", attention, level.gram)
        norm_sq = (projected * attention).sum(axis=-1)
        weighted = (attention * sim).sum(axis=-1)
        logits[start:start + len(sim)] = weighted / np.sqrt(np.maximum(norm_sq, 1e-12)) * level.scale + level.bias
    return logits


def spatial_gate(logits, feature, level, kernel=None):
    _, height, width, _ = logits.shape
    saliency = sigmoid(logits.max(axis=-1, keepdims=True))
    anchor_y, anchor_x = divmod(int(saliency.argmax()), width)
    y, x = np.ogrid[:height, :width]
    distance = np.sqrt(((y - anchor_y) ** 2 + (x - anchor_x) ** 2).astype(np.float32))
    decay = sigmoid(level.d_temp * distance)
    if kernel is not None and kernel.gate is not None:
        return kernel.gate_feature(feature, saliency, decay, level)
    gate = saliency * level.gate_w + level.gate_b
    gate /= decay[None, :, :, None]
    return feature * (1.0 + sigmoid(gate))


def nhwc(value, channels):
    if value.shape[-1] == channels:
        return value
    assert value.shape[1] == channels, value.shape
    return value.transpose(0, 2, 3, 1)


def forward(image, visual, regression, head, levels, variant, kernel=None):
    started = perf_counter()
    out, visual_ms = visual({"images": image})
    if variant == "full":
        logits = [nhwc(out[f"logits_{s}"], 87) for s in STRIDES]
        distances = [integral(nhwc(out[f"dist_{s}"], 64)) for s in STRIDES]
        return logits, distances, {
            "model_ms": visual_ms, "forward_ms": (perf_counter() - started) * 1000,
        }
    stage = perf_counter()
    inputs, global_scores = {}, {}
    if variant != "visual-head":
        for s, level in zip(STRIDES, levels):
            channels = level.flat.shape[-1]
            inputs[f"embed_{s}"] = normalize(nhwc(out[f"embed_{s}"], channels))
            global_embedding = normalize(normalize(out[f"global_{s}"].reshape(1, channels)))
            global_scores[s] = global_embedding @ level.flat.T
            if variant == "classifier":
                inputs[f"global_sim_{s}"] = global_scores[s].reshape(1, 1, 1, -1)
    normalization_ms = (perf_counter() - stage) * 1000

    stage = perf_counter()
    if head is not None:
        projected, head_run_ms = head(inputs)
    else:
        projected, head_run_ms = out, 0.0
    head_ms = (perf_counter() - stage) * 1000

    stage = perf_counter()
    logits = []
    for s, level in zip(STRIDES, levels):
        size = image.shape[0] // s
        count = level.mask.shape[0]
        if variant in ("projection", "native"):
            if variant == "projection":
                similarity = nhwc(projected[f"similarity_{s}"], len(level.flat))
            else:
                vectors = np.ascontiguousarray(inputs[f"embed_{s}"].reshape(-1, level.flat.shape[-1]))
                similarity = vectors @ level.flat.T
            value = fuse_prototypes(similarity, global_scores[s], level, kernel)
        else:
            value = nhwc(projected[f"logits_{s}"], count)
        logits.append(value.reshape(1, size, size, count))
    fusion_ms = (perf_counter() - stage) * 1000

    stage = perf_counter()
    gates = {f"gate_{s}": spatial_gate(value, nhwc(out[f"feat_{s}"], {8: 128, 16: 256, 32: 512}[s]), level, kernel)
             for s, value, level in zip(STRIDES, logits, levels)}
    gating_ms = (perf_counter() - stage) * 1000
    distances, regression_ms = regression(gates)
    distances = [integral(distances[f"dist_{s}"]) for s in STRIDES]
    return logits, distances, {
        "visual_ms": visual_ms, "normalization_ms": normalization_ms, "head_ms": head_ms,
        "head_run_ms": head_run_ms, "fusion_ms": fusion_ms, "gating_ms": gating_ms,
        "dynamic_ms": normalization_ms + head_ms + fusion_ms + gating_ms,
        "regression_ms": regression_ms, "forward_ms": (perf_counter() - started) * 1000,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=("projection", "classifier", "visual-head", "full", "native"))
    parser.add_argument("--head", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "downloads/ovcod")
    parser.add_argument("--visual", type=Path, default=ROOT / "models/sddf-s-visual.bin")
    parser.add_argument("--regression", type=Path, default=ROOT / "models/sddf-s-regression.bin")
    parser.add_argument("--bank", type=Path, default=ROOT / "board-assets/sddf-s-ovcod-text-bank.npz")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--kernel", type=Path)
    args = parser.parse_args()
    if (args.variant in ("projection", "classifier")) != (args.head is not None):
        parser.error("--head is required for projection/classifier and unused for visual-head/native")
    if args.variant in ("full", "visual-head") and args.visual == ROOT / "models/sddf-s-visual.bin":
        parser.error("provide the combined model via --visual")
    if args.variant == "native" and not args.kernel:
        parser.error("native requires --kernel")
    kernel = None
    if args.kernel:
        from native_fusion import NativeFusion
        kernel = NativeFusion(args.kernel)

    cv2.setNumThreads(1)
    images = json.loads((args.data / "deployment-sample.json").read_text())["test"][:args.limit]
    levels, regression = [], None
    if args.variant != "full":
        with np.load(args.bank, allow_pickle=False) as bank:
            levels = [DynamicLevel(bank, stride) for stride in STRIDES]
        regression = BoardGraph(args.regression)
    visual = BoardGraph(args.visual)
    head = BoardGraph(args.head) if args.head else None

    rows = []
    for row in images:
        filename = row["file_name"]
        original = cv2.imread(str(args.data / "images/test" / filename))
        if original is None:
            raise ValueError(f"Cannot read {filename}")
        image, transform = preprocess(original)
        if not rows:
            forward(image, visual, regression, head, levels, args.variant, kernel)
        logits, distances, timings = forward(image, visual, regression, head, levels, args.variant, kernel)
        detections = decode(logits, distances, transform, original.shape, conf=0.001)
        rows.append({"id": row["id"], "file_name": filename, "detections": detections, **timings})
        detail = (f"model={timings['model_ms']:.1f} ms" if args.variant == "full" else
                  f"head={timings['head_ms']:.1f} ms CPU fusion={timings['fusion_ms']:.1f} ms")
        print(f"{filename} {len(detections)} boxes, forward={timings['forward_ms']:.1f} ms {detail}", flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(rows, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
