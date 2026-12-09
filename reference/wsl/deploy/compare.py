"""Compare FP32 and X5 results on the released OVCOD-D smoke-test subset."""
import csv
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "downloads/ovcod"
RESULTS = ROOT / "results"


def iou(box, other):
    a, b = box["xyxy"], other["xyxy"]
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = max(0, a[2] - a[0]) * max(0, a[3] - a[1]) + max(0, b[2] - b[0]) * max(0, b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def ground_truth(row):
    objects = []
    for obj in row["objects"]:
        x, y, w, h = obj["bbox"]
        objects.append({"xyxy": [x, y, x + w, y + h], "cls": obj["category_id"]})
    return objects


def match(predictions, reference):
    by_class = {}
    for i, box in enumerate(reference):
        by_class.setdefault(box["cls"], {})[i] = box
    matches = []
    for prediction in predictions:
        options = by_class.get(prediction["cls"], {})
        if not options:
            continue
        overlap, key = max((iou(prediction, box), i) for i, box in options.items())
        if overlap >= 0.5:
            matches.append(overlap)
            del options[key]
    return matches


def draw(original, boxes, labels, title, color, totals):
    h, w = original.shape[:2]
    scale = min(352 / w, 224 / h)
    thumbnail = cv2.resize(original, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    panel = np.full((275, 376, 3), 26, dtype=np.uint8)
    x0 = (376 - thumbnail.shape[1]) // 2
    y0 = 29 + (224 - thumbnail.shape[0]) // 2
    panel[y0:y0 + thumbnail.shape[0], x0:x0 + thumbnail.shape[1]] = thumbnail
    cv2.putText(panel, title, (12, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (241, 241, 241), 1, cv2.LINE_AA)
    cv2.putText(panel, totals, (12, 268), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (230, 230, 230), 1, cv2.LINE_AA)
    for box in boxes:
        x1, y1, x2, y2 = np.rint(np.asarray(box["xyxy"]) * scale).astype(int)
        x1, y1, x2, y2 = x1 + x0, y1 + y0, x2 + x0, y2 + y0
        cv2.rectangle(panel, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        text = labels[box["cls"]] + (f' {box["score"]:.4f}' if "score" in box else "")
        width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)[0][0]
        point = (min(x1, 364 - width), max(y0 + 12, y1 - 3))
        cv2.putText(panel, text, point, cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(panel, text, point, cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
    return panel


def main():
    manifest = json.loads((DATA / "deployment-sample.json").read_text())
    images = manifest["test"]
    names = {obj["id"]: obj["name"] for obj in manifest["categories"]}
    fp, bp = ({row["id"]: row for row in json.loads((RESULTS / f"{kind}.json").read_text())}
              for kind in ("float", "bpu"))
    assert set(fp) == set(bp) == {row["id"] for row in images}
    rows, matched_ious = [], []
    for image in images:
        identifier = image["id"]
        filename = image["file_name"]
        a, b = fp[identifier], bp[identifier]
        assert a["file_name"] == b["file_name"] == filename
        truth = ground_truth(image)
        float_boxes, bpu_boxes = a["detections"], b["detections"]
        pairs = match(float_boxes, bpu_boxes)
        matched_ious.extend(pairs)
        rows.append({
            "image_id": identifier, "filename": filename,
            "split": "base" if all(x["cls"] < 40 for x in truth) else "novel",
            "annotated_objects": len(truth),
            "float_boxes": len(float_boxes), "bpu_boxes": len(bpu_boxes),
            "paired_boxes": len(pairs),
            "float_gt_matches": len(match(float_boxes, truth)), "bpu_gt_matches": len(match(bpu_boxes, truth)),
            "same_top_class": int(bool(float_boxes and bpu_boxes and float_boxes[0]["cls"] == bpu_boxes[0]["cls"])),
            **{f"{kind}_{metric}": value[metric] for kind, value in (("float", a), ("bpu", b))
               for metric in ("forward_ms", "visual_ms", "dynamic_ms", "regression_ms")},
        })
    with (RESULTS / "per-image.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    sum_fields = ["annotated_objects", "float_boxes", "bpu_boxes", "paired_boxes", "float_gt_matches", "bpu_gt_matches", "same_top_class"]
    summary = {"images": len(rows)}
    for field in sum_fields:
        summary[field] = sum(row[field] for row in rows)
    summary["mean_iou_matched"] = float(np.mean(matched_ious)) if matched_ious else None
    summary["timing_medians_ms"] = {col: float(np.median([row[col] for row in rows]))
                                    for col in rows[0] if col.endswith("_ms")}
    summary["by_split"] = {name: {field: sum(row[field] for row in rows if row["split"] == name)
                                  for field in ("annotated_objects", "float_gt_matches", "bpu_gt_matches")}
                            for name in ("base", "novel")}
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # Show highest-scoring prediction within annotated classes, like an
    # annotation-conditioned inspection, and keep all predictions in JSON/CSV.
    display = [row for row in rows if row["float_gt_matches"] and row["bpu_gt_matches"]][:4]
    differences = sorted(rows, key=lambda row: abs(row["float_gt_matches"] - row["bpu_gt_matches"]), reverse=True)
    display += [row for row in differences if row not in display][:6 - len(display)]
    originals = {im["id"]: im for im in images}
    montage = []
    for row in display:
        key = row["image_id"]
        original = cv2.imread(str(DATA / "images/test" / row["filename"]))
        gt = ground_truth(originals[key])
        classes = {box["cls"] for box in gt}
        panels = [draw(original, gt, names, "OVCOD-D ground truth", (239, 217, 94), row["filename"])]
        for tag, result, color in (("WSL FP32", fp, (147, 237, 143)), ("RDK X5 INT8 + CPU", bp, (72, 196, 255))):
            filtered = [box for box in result[key]["detections"] if box["cls"] in classes]
            panels.append(draw(original, filtered[:1], names, tag, color, "Top prediction within annotated classes"))
        montage.append(np.hstack(panels))
    if not cv2.imwrite(str(RESULTS / "sddf-s-comparison.jpg"), np.vstack(montage)):
        raise RuntimeError("Could not write comparison image")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
