"""Predict with the existing SDDF deployment graphs and postprocessor."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import gzip
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from run_batch import BoardGraph, FloatGraph, output_float
from run_optimized import nhwc
from vision_io import STRIDES, decode_sparse, preprocess

MODELS = {
    'float-precise': Path('sddf-l-quant/export/accelerated/full-convsum-precise/sddf-l-full.onnx'),
    'bpu-mixed': Path('sddf-l-quant/board/models/bpu-mixed.bin'),
    'bpu-int8': Path('sddf-l-quant/board/models/bpu-int8.bin'),
    'bpu-int16': Path('sddf-l-quant/board/models/bpu-int16.bin'),
}


class CudaFloatGraph(FloatGraph):
    def __init__(self, path, threads):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.graph = ort.InferenceSession(
            str(path),
            sess_options=options,
            providers=[
                ("CUDAExecutionProvider", {
                    "use_tf32": "0",
                    "gpu_mem_limit": str(1400 * 1024 * 1024),
                    "arena_extend_strategy": "kSameAsRequested",
                    "cudnn_conv_algo_search": "HEURISTIC",
                    "cudnn_conv_use_max_workspace": "0",
                }),
                "CPUExecutionProvider",
            ],
        )
        if self.graph.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("Unable to initialize the CUDA execution provider")
        self.names = [node.name for node in self.graph.get_outputs()]

def serialize_predictions(jobs, transform, shape, image_id):
    rows = []
    for stream, outputs in jobs:
        logits = [nhwc(outputs[f"logits_{stride}"], 87) for stride in STRIDES]
        distributions = [nhwc(outputs[f"dist_{stride}"], 64) for stride in STRIDES]
        detections = decode_sparse(logits, distributions, transform, shape, 0.001)
        # A model's outputs must reach its stream in image order, even when
        # two postprocessing jobs complete out of order.
        line = json.dumps(
            {"id": image_id, "detections": detections}, separators=(",", ":"), allow_nan=False,
        ) + "\n"
        rows.append((stream, line))
    return rows

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("variants", nargs="+", choices=MODELS)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--sample", type=Path)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    board = args.variants[0].startswith("bpu-")
    if any(v.startswith("bpu-") != board for v in args.variants):
        parser.error("Select variants from a single execution backend")
    if len(set(args.variants)) != len(args.variants):
        parser.error("Select each variant only once")
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    images = json.loads(args.annotations.read_text())["images"]
    if args.sample:
        images = json.loads(args.sample.read_text())["test"]
    stop = None if args.limit is None else args.start + args.limit
    images = images[args.start:stop]
    if not images:
        parser.error("No images selected")

    if args.cuda:
        if board:
            parser.error("--cuda is for FP32 ONNX only")
        import onnxruntime as ort
        ort.preload_dlls(directory="")
    float_graph = CudaFloatGraph if args.cuda else FloatGraph
    models = [BoardGraph(MODELS[v]) if board else float_graph(MODELS[v], args.threads)
              for v in args.variants]
    start = perf_counter()
    pending = deque()
    destinations = [args.output / f"{variant}.jsonl.gz" for variant in args.variants]
    temps = [path.with_suffix(".partial.gz") for path in destinations]

    def finish():
        for out, line in pending.popleft().result():
            out.write(line)

    with ExitStack() as stack:
        streams = [stack.enter_context(gzip.open(path, "wt", compresslevel=1)) for path in temps]
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=2))
        for index, row in enumerate(images, start=1):
            image_path = args.images / row["file_name"]
            original = cv2.imread(str(image_path))
            if original is None:
                raise ValueError(f"Cannot read {image_path}")
            image, transform = preprocess(original)
            jobs = []
            if board:
                packed = models[0].pack("images", image)
                for stream, model in zip(streams, models):
                    outputs = model.model.run({model.name: {"images": packed}})[model.name]
                    outputs = {name: np.array(output_float(value, model.oq[name]), copy=True)
                               for name, value in outputs.items()}
                    jobs.append((stream, outputs))
            else:
                for stream, model in zip(streams, models):
                    outputs, _ = model({"images": image})
                    jobs.append((stream, outputs))
            pending.append(pool.submit(serialize_predictions, jobs, transform, original.shape, row["id"]))
            if len(pending) >= 3:
                finish()
            if index % 100 == 0 or index == len(images):
                print(f"Submitted {index}/{len(images)} images in {perf_counter() - start:.1f}s", flush=True)
        while pending:
            finish()
    for temp, destination in zip(temps, destinations):
        temp.replace(destination)
    print(f"Verified output for {len(images)} images per model in {perf_counter() - start:.1f}s", flush=True)

if __name__ == "__main__":
    main()
