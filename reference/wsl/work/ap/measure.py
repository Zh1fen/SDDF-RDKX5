"""Evaluate prediction streams with the LVIS protocol used by SDDF."""
import argparse
import gzip
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

from lvis import LVIS, LVISEval, LVISResults
import numpy as np

# lvis 0.5.3 still references the former NumPy alias for the built-in float.
if "float" not in vars(np):
    np.float = float

def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()

def average(precision):
    valid = precision[precision >= 0]
    return float(valid.mean()) if valid.size else None

def read_predictions(path, gt, expected):
    rows = set()
    result = []
    with gzip.open(path, "rt") as file:
        for line in file:
            row = json.loads(line)
            image_id = row["id"]
            if image_id in rows or image_id not in expected:
                raise ValueError(f"Unexpected or duplicate image ID {image_id} in {path}")
            rows.add(image_id)
            if len(row["detections"]) > 300:
                raise ValueError(f"More than 300 detections for {image_id}")
            for prediction in row["detections"]:
                x1, y1, x2, y2 = prediction["xyxy"]
                result.append({
                    "image_id": image_id,
                    "category_id": gt.get_cat_ids()[prediction["cls"]],
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "score": prediction["score"],
                })
    if rows != expected:
        raise ValueError(f"{path} has {len(rows)}/{len(expected)} required images")
    return result

def evaluate(gt, predictions, image_ids):
    lvis = LVISEval(gt, LVISResults(gt, predictions), "bbox")
    lvis.params.img_ids = sorted(image_ids)
    lvis.run()
    metrics = {key: float(value) for key, value in lvis.get_results().items() if key.startswith("AP")}
    precision = lvis.eval["precision"][:, :, :, 0]
    category_ids = lvis.params.cat_ids
    metrics["AP_base"] = average(precision[:, :, [i for i, id_ in enumerate(category_ids) if id_ < 40]])
    metrics["AP_novel"] = average(precision[:, :, [i for i, id_ in enumerate(category_ids) if id_ >= 40]])
    per_class = {str(category): {
        "name": gt.cats[category]["name"], "AP": average(precision[:, :, index]),
    } for index, category in enumerate(category_ids)}
    return metrics, per_class

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", nargs="+", type=Path)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample", type=Path)
    args = parser.parse_args()
    gt = LVIS(str(args.annotations))
    assert gt.get_cat_ids() == list(range(87))
    expected = set(gt.get_img_ids())
    if args.sample:
        expected = {row["id"] for row in json.loads(args.sample.read_text())["test"]}
    output = {
        "dataset": "OVCOD-D",
        "split": "test sample" if args.sample else "test",
        "images": len(expected),
        "boxes": sum(ann["image_id"] in expected for ann in gt.dataset["annotations"]),
        "classes": len(gt.get_cat_ids()),
        "annotations_sha256": digest(args.annotations),
        "evaluation": {
            "metric": "LVIS bbox AP",
            "lvis_version": version("lvis"),
            "AP_IoU_range": [0.5, 0.95, 0.05],
            "AP_base_category_ids": [0, 39],
            "AP_novel_category_ids": [40, 86],
            "values": "fractions; multiply by 100 for percentage points",
            "input_size": [640, 640],
            "score_threshold": 0.001,
            "nms_iou": 0.7,
            "pre_nms_limit": 30000,
            "max_detections_per_image": 300,
            "float_input": "RGB FP32",
            "board_input": "NV12, as used by the deployed BIN",
        },
        "models": {},
    }
    for path in args.predictions:
        predictions = read_predictions(path, gt, expected)
        boxes = len(predictions)
        metrics, per_class = evaluate(gt, predictions, expected)
        output["models"][path.name.removesuffix(".jsonl.gz")] = {
            "predictions_sha256": digest(path), "detections": boxes, **metrics, "per_class": per_class,
        }
        print(f"{path.name}: {boxes} detections, {metrics}", flush=True)
        del predictions
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")

if __name__ == "__main__":
    main()
