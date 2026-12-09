"""Compare the full floating-point graph to the existing split FP32 run."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from compare import match
from run_batch import FloatGraph
from run_optimized import forward
from vision_io import decode, preprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("onnx", type=Path)
    args = parser.parse_args()
    graph = FloatGraph(args.onnx, 4)
    root = Path(__file__).resolve().parents[1]
    manifest = root / "downloads/ovcod/deployment-sample.json"
    test = json.loads(manifest.read_text())["test"]
    reference = {row["id"]: row["detections"] for row in json.loads((root / "results/float.json").read_text())}
    cv2.setNumThreads(1)
    all_pairs = []
    total_boxes = 0
    for row in test:
        original = cv2.imread(str(manifest.parent / "images/test" / row["file_name"]))
        image, transform = preprocess(original)
        logits, distances, _ = forward(image, graph, None, None, (), "full")
        predictions = decode(logits, distances, transform, original.shape, conf=0.001)
        matches = match(reference[row["id"]], predictions)
        all_pairs.extend(matches)
        total_boxes += len(predictions)
    print(f"Images {len(test)}, boxes {total_boxes}, matched {len(all_pairs)}, mean IoU {np.mean(all_pairs):.10f}")
    assert total_boxes == len(all_pairs) == sum(len(x) for x in reference.values())
    assert min(all_pairs) > 0.9999


if __name__ == "__main__":
    main()
