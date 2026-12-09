"""Profile the deployed high-precision SDDF-S runtime on the RDK X5."""
import argparse
from functools import partial
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import gzip
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path
import random
from threading import Barrier, Lock
from time import perf_counter

import cv2

from run_batch import BoardGraph
from run_sparse import infer, postprocess
from vision_io import preprocess

OUT = Path("results/high-precision-benchmark")
DATA = Path("results/ap")
MODEL = Path("models/sddf-s-x5-full.bin")
REFERENCE = DATA / "full/bpu-precise.jsonl.gz"

def measure_one(board, row, inference=infer):
    start = perf_counter()
    original = cv2.imread(str(DATA / "test" / row["file_name"]))
    if original is None:
        raise ValueError(f"Cannot read {row['file_name']}")
    read_end = perf_counter()
    image, transform = preprocess(original)
    preprocess_end = perf_counter()
    logits, distributions, stages = inference(board, image)
    detections, post_stages = postprocess(
        logits, distributions, transform, original.shape, 0.001, dense=False,
    )
    finish = perf_counter()
    return {
        "id": row["id"], "file_name": row["file_name"],
        "read_ms": (read_end - start) * 1000,
        "preprocess_ms": (preprocess_end - read_end) * 1000,
        **stages, **post_stages,
        "wall_ms": (finish - start) * 1000,
        "detections_count": len(detections),
    }, detections

def write_row(stream, row):
    stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")

def serial(images):
    cv2.setNumThreads(4)
    board = BoardGraph(MODEL)
    for row in images[:10]:
        measure_one(board, row)
    timings = OUT / "full-timings.gz"
    predictions = OUT / "bpu-precise.jsonl.gz"
    matches, detections_count = 0, 0
    started = perf_counter()
    with gzip.open(REFERENCE, "rt") as reference, \
            gzip.open(timings.with_suffix(".partial.gz"), "wt", compresslevel=1) as timing_stream, \
            gzip.open(predictions.with_suffix(".partial.gz"), "wt", compresslevel=1) as prediction_stream:
        for index, row in enumerate(images, 1):
            reference_row = json.loads(next(reference))
            assert reference_row["id"] == row["id"]
            info, detections = measure_one(board, row)
            exact = detections == reference_row["detections"]
            matches += exact
            detections_count += len(detections)
            write_row(timing_stream, {**info, "matches_reference": exact})
            write_row(prediction_stream, {"id": row["id"], "detections": detections})
            if index % 250 == 0 or index == len(images):
                print(f"Serial {index}/{len(images)} in {perf_counter()-started:.1f}s, exact {matches}/{index}", flush=True)
        assert not reference.readline()
    timings.with_suffix(".partial.gz").replace(timings)
    predictions.with_suffix(".partial.gz").replace(predictions)
    (OUT / "serial-meta.json").write_text(json.dumps({
        "images": len(images), "warmup_images": 10, "opencv_threads": 4,
        "reference_matches": matches, "detections": detections_count,
        "run_wall_seconds_including_test_io": perf_counter() - started,
    }, indent=2) + "\n")

def parallel_worker(images, barrier):
    cv2.setNumThreads(1)
    board = BoardGraph(MODEL)
    for row in images[:3]:
        measure_one(board, row)
    barrier.wait(timeout=90)
    start = perf_counter()
    records = [measure_one(board, row) for row in images]
    stop = perf_counter()
    rows = [{
        **info, "detection_digest": digest(detections),
    } for info, detections in records]
    return start, stop, rows

def digest(detections):
    content = json.dumps(detections, separators=(",", ":"), allow_nan=False).encode()
    return sha256(content).hexdigest()

def parallel(images):
    sample = random.Random(20261129).sample(images, 240)
    selected = {row["id"] for row in sample}
    with gzip.open(REFERENCE, "rt") as stream:
        refs = {row["id"]: digest(row["detections"])
                for row in map(json.loads, stream) if row["id"] in selected}
    assert refs.keys() == selected
    ctx = multiprocessing.get_context("spawn")
    for workers in (1, 2, 4, 8):
        with ctx.Manager() as manager, ProcessPoolExecutor(
            max_workers=workers, mp_context=ctx,
        ) as pool:
            barrier = manager.Barrier(workers)
            futures = [pool.submit(parallel_worker, sample[i::workers], barrier) for i in range(workers)]
            results = [future.result() for future in futures]
        rows = [row for _, _, batch in results for row in batch]
        duration = max(stop for _, stop, _ in results) - min(start for start, _, _ in results)
        assert {row["id"] for row in rows} == selected
        matches = sum(row["detection_digest"] == refs[row["id"]] for row in rows)
        timing = {
            "workers": workers, "images": len(rows), "elapsed_seconds": duration,
            "opencv_threads_per_worker": 1, "warmup_images_per_worker": 3,
            "fps": len(rows) / duration, "reference_matches": matches,
            "frames": rows,
        }
        (OUT / f"pipeline-{workers}.json").write_text(json.dumps(timing, indent=2) + "\n")
        print(f"Pipeline {workers} workers: {len(rows) / duration:.3f} FPS, exact {matches}/{len(rows)}", flush=True)

def shared_worker(board, images, barrier, locked_inference):
    for row in images[:3]:
        measure_one(board, row, locked_inference)
    barrier.wait(timeout=60)
    start = perf_counter()
    records = [measure_one(board, row, locked_inference) for row in images]
    stop = perf_counter()
    rows = [{**info, "detection_digest": digest(detections)} for info, detections in records]
    return start, stop, rows


def shared(images):
    sample = random.Random(20261129).sample(images, 240)
    selected = {row["id"] for row in sample}
    with gzip.open(REFERENCE, "rt") as stream:
        refs = {row["id"]: digest(row["detections"])
                for row in map(json.loads, stream) if row["id"] in selected}
    assert refs.keys() == selected
    cv2.setNumThreads(1)
    board = BoardGraph(MODEL)
    single_request = Lock()

    def locked_inference(graph, image):
        started = perf_counter()
        with single_request:
            entered = perf_counter()
            logits, dist, stages = infer(graph, image)
        stages["shared_request_wait_ms"] = (entered - started) * 1000
        return logits, dist, stages

    for workers in (4, 8):
        barrier = Barrier(workers)
        run = partial(shared_worker, board, barrier=barrier, locked_inference=locked_inference)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(run, sample[i::workers]) for i in range(workers)]
            results = [future.result() for future in futures]
        rows = [row for _, _, batch in results for row in batch]
        duration = max(stop for _, stop, _ in results) - min(start for start, _, _ in results)
        assert {row["id"] for row in rows} == selected
        matches = sum(row["detection_digest"] == refs[row["id"]] for row in rows)
        timing = {
            "workers": workers, "images": len(rows), "elapsed_seconds": duration,
            "opencv_threads": 1, "warmup_images_per_worker": 3,
            "model_instances": 1, "maximum_concurrent_model_calls": 1,
            "fps": len(rows) / duration, "reference_matches": matches, "frames": rows,
        }
        (OUT / f"pipeline-shared-{workers}.json").write_text(json.dumps(timing, indent=2) + "\n")
        print(f"Shared model, {workers} workers: {len(rows) / duration:.3f} FPS, exact {matches}/{len(rows)}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("shared",))
    args = parser.parse_args()
    images = json.loads((DATA / "test.json").read_text())["images"]
    assert len(images) == len({row["id"] for row in images}) == 4354
    shared(images)

if __name__ == "__main__":
    main()
