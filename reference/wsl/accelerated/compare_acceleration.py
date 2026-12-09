"""Score the same 24 images and compare hardware timing across deployments."""
import argparse
import json
from pathlib import Path

import numpy as np

from compare import ground_truth, match


def read(path):
    rows = json.loads(path.read_text())
    indexed = {row["id"]: row for row in rows}
    if len(rows) != len(indexed):
        raise ValueError(f"Duplicate image IDs in {path}")
    return indexed


def summarize(images, runs):
    report = {}
    for label, run in runs.items():
        if len(run) != len(images):
            raise ValueError(f"{label} has {len(run)} results for {len(images)} images")
        common_timings = set.intersection(*(set(row) for row in run.values()))
        timing = {key: {f"p{pct}": float(np.percentile([row[key] for row in run.values()], pct))
                        for pct in (50, 95)} for key in sorted(common_timings) if key.endswith("_ms")}
        pairs = {"float": [], "baseline": []}
        n_boxes, gt_matches, n_objects = 0, 0, 0
        split = {}
        top_class = 0
        for image in images:
            i = image["id"]
            assert run[i]["file_name"] == image["file_name"]
            truth = ground_truth(image)
            estimates = run[i]["detections"]
            n_boxes += len(estimates)
            matched = len(match(estimates, truth))
            gt_matches += matched
            n_objects += len(truth)
            group = "base" if all(box["cls"] < 40 for box in truth) else "novel"
            subtotal = split.setdefault(group, {"ground_truth": 0, "matched": 0})
            subtotal["ground_truth"] += len(truth)
            subtotal["matched"] += matched
            for ref, overlaps in pairs.items():
                overlaps.extend(match(runs[ref][i]["detections"], estimates))
            reference = runs["float"][i]["detections"]
            top_class += bool(estimates and reference and estimates[0]["cls"] == reference[0]["cls"])
        report[label] = {
            "images": len(images), "boxes": n_boxes, "ground_truth": n_objects, "gt_matched": gt_matches,
            "top_class_vs_float": top_class,
            "by_split": split,
            "against": {ref: {"matches": len(ious), "mean_iou": float(np.mean(ious)) if ious else None}
                        for ref, ious in pairs.items()},
            "timing_ms": timing,
        }
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    parser.add_argument("variant", type=Path, nargs="+")
    args = parser.parse_args()
    manifest = json.loads((args.root / "downloads/ovcod/deployment-sample.json").read_text())
    runs = {"float": read(args.root / "results/float.json"), "baseline": read(args.root / "results/bpu.json")}
    for path in args.variant:
        runs[path.stem] = read(path)
    result = summarize(manifest["test"], runs)
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for label, data in result.items():
        timing = " ".join(f"{key}={value['p50']:.2f}" for key, value in data["timing_ms"].items())
        print(f"{label}: GT {data['gt_matched']}/{data['ground_truth']}, boxes={data['boxes']}, "
              f"top-class={data['top_class_vs_float']}, vs FP32={data['against']['float']}, {timing}")


if __name__ == "__main__":
    main()
