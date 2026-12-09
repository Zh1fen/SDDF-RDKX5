"""Evaluate Fixed AP on the retained OVCOD-D prediction streams."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from lvis import LVIS, LVISResults, LVISEval

from measure import read_predictions

def run(input_file, output_file):
    ground_truth = LVIS("downloads/ovcod/annotations/test.json")
    predictions = read_predictions(input_file, ground_truth, set(ground_truth.get_img_ids()))
    buckets = defaultdict(list)
    for row in predictions:
        buckets[row["category_id"]].append(row)
    selected = [row for category in buckets.values()
                for row in sorted(category, key=lambda item: item["score"], reverse=True)[:10000]]
    fixed = LVISEval(ground_truth, LVISResults(ground_truth, selected, max_dets=-1), "bbox")
    fixed.params.max_dets = -1
    fixed.run()
    metrics = {k: float(v) for k, v in fixed.get_results().items() if k.startswith("AP")}
    output_file.write_text(json.dumps({
        "input_detections": len(predictions), "evaluated_detections": len(selected),
        "categories_with_at_least_10000_candidates": sum(len(value) >= 10000 for value in buckets.values()),
        "metrics": metrics,
    }, indent=2) + "\n")
    print(input_file, metrics, flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.input, args.output)
