"""Benchmark SDDF-S with DFL evaluated at candidate positions."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from run_batch import BoardGraph, output_float
from run_optimized import nhwc
from vision_io import STRIDES, decode, decode_sparse, integral, preprocess

ROOT = Path(__file__).resolve().parents[1]


def elapsed(start):
    return (perf_counter() - start) * 1000


def infer(board, image):
    start = perf_counter()
    packed = board.pack("images", image)
    nv12_ms = elapsed(start)
    start = perf_counter()
    raw = board.model.run({board.name: {"images": packed}})[board.name]
    model_ms = elapsed(start)
    start = perf_counter()
    logits, distributions = [], []
    for stride in STRIDES:
        cls, dist = f"logits_{stride}", f"dist_{stride}"
        logits.append(nhwc(output_float(raw[cls], board.oq[cls]), 87))
        distributions.append(nhwc(output_float(raw[dist], board.oq[dist]), 64))
    return logits, distributions, {
        "nv12_ms": nv12_ms, "model_ms": model_ms, "output_ms": elapsed(start),
    }


def postprocess(logits, distributions, transform, image_shape, conf, dense):
    start = perf_counter()
    timing = {}
    if dense:
        distances = [integral(value) for value in distributions]
        timing["dfl_ms"] = elapsed(start)
        decode_start = perf_counter()
        result = decode(logits, distances, transform, image_shape, conf)
        timing["decode_ms"] = elapsed(decode_start)
    else:
        result = decode_sparse(logits, distributions, transform, image_shape, conf, timing)
    timing["postprocess_ms"] = elapsed(start)
    return result, timing


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", "--visual", type=Path, default=ROOT / "models/sddf-s-sf-glu-bpu.bin")
    parser.add_argument("--data", type=Path, default=ROOT / "downloads/ovcod")
    parser.add_argument("--output", type=Path, default=ROOT / "results/x5-full-rerun.json")
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--compare-dense", action="store_true")
    parser.add_argument("--opencv-threads", type=int, default=4)
    args = parser.parse_args()
    if not 0.0 <= args.conf <= 1.0:
        parser.error("--conf must be between 0 and 1")
    if args.opencv_threads < 1:
        parser.error("--opencv-threads must be positive")
    cv2.setNumThreads(args.opencv_threads)
    images = json.loads((args.data / "deployment-sample.json").read_text())["test"][:args.limit]
    if not images:
        parser.error("The test manifest and limit selected zero images")
    board = BoardGraph(args.model)

    rows = []
    for index, sample in enumerate(images):
        filename = sample["file_name"]
        start = perf_counter()
        original = cv2.imread(str(args.data / "images/test" / filename))
        if original is None:
            raise ValueError(f"Cannot read {filename}")
        read_ms = elapsed(start)
        start = perf_counter()
        image, transform = preprocess(original)
        preprocess_ms = elapsed(start)
        if args.compare_dense:
            cv2.setNumThreads(1)
            start = perf_counter()
            dense_image, dense_transform = preprocess(original)
            dense_preprocess_ms = elapsed(start)
            cv2.setNumThreads(args.opencv_threads)
            if dense_transform != transform or not np.array_equal(dense_image, image):
                raise AssertionError(f"OpenCV thread count changed the resized image on {filename}")
        post_args = (transform, original.shape, args.conf)

        if index == 0:
            warm_logits, warm_dist, _ = infer(board, image)
            postprocess(warm_logits, warm_dist, *post_args, dense=False)
            if args.compare_dense:
                postprocess(warm_logits, warm_dist, *post_args, dense=True)

        logits, distributions, stages = infer(board, image)
        if args.compare_dense and index % 2 == 0:
            reference, dense_timing = postprocess(logits, distributions, *post_args, dense=True)
        detections, sparse_timing = postprocess(logits, distributions, *post_args, dense=False)
        if args.compare_dense:
            if index % 2:
                reference, dense_timing = postprocess(logits, distributions, *post_args, dense=True)
            if reference != detections:
                raise AssertionError(f"Detection results changed on {filename}")
        row = {"id": sample["id"], "file_name": filename, "detections": detections,
               "read_ms": read_ms, "preprocess_ms": preprocess_ms, **stages, **sparse_timing}
        core_ms = sum(stages.values())
        row["forward_ms"] = core_ms + sparse_timing["candidate_ms"] + sparse_timing["dfl_ms"]
        row["inference_postprocess_ms"] = core_ms + sparse_timing["postprocess_ms"]
        row["total_ms"] = read_ms + preprocess_ms + row["inference_postprocess_ms"]
        if args.compare_dense:
            row.update({f"dense_{key}": value for key, value in dense_timing.items()})
            row["dense_preprocess_ms"] = dense_preprocess_ms
            row["dense_forward_ms"] = core_ms + dense_timing["dfl_ms"]
            row["dense_total_ms"] = read_ms + dense_preprocess_ms + core_ms + dense_timing["postprocess_ms"]
        rows.append(row)
        print(f"{filename} {len(detections)} boxes, DFL {row['dfl_ms']:.2f} ms "
              f"at {row['dfl_positions']}/{row['total_positions']} positions, "
              f"total={row['total_ms']:.1f} ms", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
