"""Prepare OVCOD-D, run a compiled SDDF BIN, and score its full test predictions."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
ANNOTATIONS = Path("downloads/ovcod/annotations/test.json")
IMAGES = Path("downloads/ovcod/images/test")
TEST_IMAGES = 4354
CATEGORY_IDS = list(range(87))
SCORE_THRESHOLD = 0.001


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def test_images(annotations):
    images = json.loads(annotations.read_text())["images"]
    if len(images) != TEST_IMAGES or len({row["id"] for row in images}) != TEST_IMAGES:
        raise ValueError(f"Expected {TEST_IMAGES} distinct OVCOD-D test images in {annotations}")
    return images


def prepare(archive):
    expected = next(
        line.split()[0] for line in Path("recipes/assets.sha256").read_text().splitlines()
        if line.split()[1] == str(ANNOTATIONS)
    )
    if not ANNOTATIONS.is_file() or sha256(ANNOTATIONS) != expected:
        raise ValueError(f"Missing or invalid {ANNOTATIONS}. Run bash recipes/fetch_assets.sh test-annotations.")
    paths = [IMAGES / row["file_name"] for row in test_images(ANNOTATIONS)]
    missing = [path for path in paths if not path.is_file() or not path.stat().st_size]
    if not missing:
        print(f"Reusing {len(paths)} OVCOD-D test images in {IMAGES}")
        return

    if archive is None:
        sys.path.insert(0, str(ROOT))
        from sample_ovcod import SIZE, URL

        archive = Path("downloads/ovcod-images.zip")
        if not archive.is_file() or archive.stat().st_size != SIZE:
            partial = archive.with_suffix(".zip.part")
            subprocess.run(
                ["curl", "--fail", "--location", "--retry", "3", "--continue-at", "-",
                 "--output", str(partial), URL],
                check=True,
            )
            if partial.stat().st_size != SIZE:
                raise ValueError(f"Unexpected size for {partial}. See docs/benchmark.md.")
            partial.replace(archive)

    IMAGES.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as source:
        for index, target in enumerate(missing, start=1):
            payload = source.read(f"images/test/{target.name}")  # zipfile checks each member's CRC
            temporary = target.with_suffix(".part")
            temporary.write_bytes(payload)
            temporary.replace(target)
            if index % 500 == 0 or index == len(missing):
                print(f"Extracted {index}/{len(missing)} missing test images", flush=True)


def predict(model, annotations, images_dir, output):
    import cv2

    sys.path[:0] = [str(ROOT / "deploy"), str(ROOT / "accelerated")]
    from run_batch import BoardGraph
    from run_sparse import infer
    from vision_io import decode_sparse, preprocess

    images = test_images(annotations)
    cv2.setNumThreads(2)
    board = BoardGraph(model)
    started = perf_counter()
    temporary = output.with_suffix(".part")
    with gzip.open(temporary, "wt", compresslevel=1) as stream:
        for index, row in enumerate(images, start=1):
            path = images_dir / row["file_name"]
            original = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if original is None:
                raise ValueError(f"Could not read test image {path}")
            image, transform = preprocess(original)
            logits, distributions, _ = infer(board, image)
            detections = decode_sparse(logits, distributions, transform, original.shape, SCORE_THRESHOLD)
            stream.write(json.dumps({"id": row["id"], "detections": detections},
                                    separators=(",", ":"), allow_nan=False) + "\n")
            if index % 100 == 0 or index == len(images):
                print(f"Predicted {index}/{len(images)} images ({perf_counter() - started:.1f}s)", flush=True)
    temporary.replace(output)


def read_predictions(path, image_ids):
    seen, predictions = set(), []
    with gzip.open(path, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            image_id, detections = row["id"], row["detections"]
            if image_id not in image_ids or image_id in seen:
                raise ValueError(f"Unexpected or duplicate image ID {image_id} in {path}")
            seen.add(image_id)
            if len(detections) > 300:
                raise ValueError(f"Too many detections for image {image_id}")
            for detection in detections:
                x1, y1, x2, y2 = detection["xyxy"]
                predictions.append({
                    "image_id": image_id, "category_id": CATEGORY_IDS[detection["cls"]],
                    "bbox": [x1, y1, x2 - x1, y2 - y1], "score": detection["score"],
                })
    if seen != image_ids:
        raise ValueError(f"{path} covers {len(seen)}/{len(image_ids)} images")
    return predictions


def read_speed(results):
    speed = {}
    for workers in (1, 8):
        trials = []
        for repeat in (1, 2):
            path = results / "speed" / f"round-{repeat}" / f"workers-{workers}.log"
            log = path.read_text()
            if not re.search(r"^[ \t]*Frame[ \t]+count[ \t]+is:[ \t]*200[ \t]*$", log, re.MULTILINE):
                raise ValueError(f"Expected a complete 200-frame run in {path}")
            trial = {}
            for key, label in (("fps", r"Frame\s+rate"), ("mean_latency_ms", r"Average\s+latency")):
                match = re.search(rf"{label}\s+is:\s+([\d.]+)", log)
                if match is None or float(match[1]) <= 0:
                    raise ValueError(f"Missing {key} in {path}")
                trial[key] = float(match[1])
            trials.append(trial)
        speed[workers] = {
            "fps": sum(trial["fps"] for trial in trials) / len(trials),
            "mean_latency_ms": sum(trial["mean_latency_ms"] for trial in trials) / len(trials),
            "trials": trials,
        }
    return speed


def score(annotations, directory):
    from lvis import LVIS, LVISEval, LVISResults
    import numpy as np

    # LVIS 0.5.3 uses the alias removed in NumPy 1.24.
    if "float" not in vars(np):
        np.float = float
    gt = LVIS(str(annotations))
    image_ids = {row["id"] for row in test_images(annotations)}
    if gt.get_cat_ids() != CATEGORY_IDS:
        raise ValueError("Expected OVCOD-D category IDs 0–86 in their training order")

    path = directory / "predictions.jsonl.gz"
    predictions = read_predictions(path, image_ids)
    if predictions:
        detections = LVISResults(gt, predictions, max_dets=300)
    else:
        # LVISResults 0.5.3 indexes the first detection even when the list is empty.
        detections = LVIS(str(annotations))
        detections.dataset["annotations"] = []
        detections._create_index()
    evaluator = LVISEval(gt, detections, "bbox")
    evaluator.params.img_ids = sorted(image_ids)
    evaluator.run()

    metrics = {key: float(value) * 100 for key, value in evaluator.get_results().items()
               if key.startswith("AP") and value >= 0}
    precision = evaluator.eval["precision"][:, :, :, 0]
    for key, partition in (("AP_base", precision[:, :, :40]), ("AP_novel", precision[:, :, 40:])):
        valid = partition[partition >= 0]
        if valid.size:
            metrics[key] = float(valid.mean()) * 100

    by_class = {}
    for index, category in enumerate(CATEGORY_IDS):
        values = precision[:, :, index]
        valid = values[values >= 0]
        by_class[category] = float(valid.mean()) * 100 if valid.size else None

    speed = read_speed(directory)
    result = {
        "dataset": "OVCOD-D test", "images": len(image_ids), "detections": len(predictions),
        "model_sha256": (directory / "model.sha256").read_text().split()[0],
        "annotations_sha256": sha256(annotations), "predictions_sha256": sha256(path),
        "ap_percent": metrics, "ap_by_category_percent": by_class, "runtime": speed,
    }
    output = directory / "metrics.json"
    temporary = output.with_suffix(".part")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(output)
    print(f"AP {metrics['AP']:.2f}  |  FPS (1 worker) {speed[1]['fps']:.2f}  |  "
          f"FPS (8 workers) {speed[8]['fps']:.2f}\nResults: {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    dataset = commands.add_parser("prepare")
    dataset.add_argument("--archive", type=Path)
    board = commands.add_parser("predict")
    for name in ("model", "annotations", "images", "output"):
        board.add_argument(name, type=Path)
    evaluator = commands.add_parser("score")
    evaluator.add_argument("annotations", type=Path)
    evaluator.add_argument("results", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.archive)
    elif args.command == "predict":
        predict(args.model, args.annotations, args.images, args.output)
    else:
        score(args.annotations, args.results)


if __name__ == "__main__":
    main()
