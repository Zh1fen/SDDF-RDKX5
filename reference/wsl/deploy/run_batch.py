import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from dynamic_head import DynamicLevel
from vision_io import STRIDES, decode, integral, nv12, preprocess, rgb_nchw

DTYPES = {
    "F32": np.float32, "F16": np.float16, "S32": np.int32,
    "S16": np.int16, "S8": np.int8, "U8": np.uint8,
}


def quant_params(q, ndim):
    scale = np.asarray(q.scale, dtype=np.float32).reshape(-1)
    zero = np.asarray(q.zero_point, dtype=np.float32).reshape(-1)
    shape = [1] * ndim
    if scale.size > 1:
        shape[q.axis] = scale.size
    return scale.reshape(shape), (zero.reshape(shape) if zero.size > 1 else zero.item() if zero.size else 0.0)


def output_float(x, q):
    if np.issubdtype(x.dtype, np.floating):
        return x.astype(np.float32, copy=False)
    if q.quant_type.name != "SCALE":
        raise ValueError(f"Unsupported quantized output: {q.quant_type}")
    scale, zero = quant_params(q, x.ndim)
    return (x.astype(np.float32) - zero) * scale


class BoardGraph:
    def __init__(self, path):
        from hbm_runtime import HB_HBMRuntime
        self.model = HB_HBMRuntime(str(path))
        self.name, = self.model.model_names
        self.shapes = self.model.input_shapes[self.name]
        self.dtypes = self.model.input_dtypes[self.name]
        self.iq = self.model.input_quants[self.name]
        self.oq = self.model.output_quants[self.name]
        print(f"{self.name} input: {self.shapes} {self.dtypes}", flush=True)

    def pack(self, name, x):
        dtype = self.dtypes[name].name
        if dtype == "NV12":
            return nv12(x)
        shape = tuple(self.shapes[name])
        if x.shape != shape:
            x = x.transpose(0, 3, 1, 2)
        if x.shape != shape:
            raise ValueError(f"Expected {name} {shape}, got {x.shape}")
        target = DTYPES[dtype]
        if np.issubdtype(target, np.integer) and self.iq[name].quant_type.name == "SCALE":
            scale, zero = quant_params(self.iq[name], x.ndim)
            bounds = np.iinfo(target)
            x = np.rint(x / scale + zero).clip(bounds.min, bounds.max)
        return np.ascontiguousarray(x, dtype=target)

    def __call__(self, inputs):
        feed = {name: self.pack(name, value) for name, value in inputs.items()}
        start = perf_counter()
        outputs = self.model.run({self.name: feed})[self.name]
        elapsed = (perf_counter() - start) * 1000
        return {name: output_float(x, self.oq[name]) for name, x in outputs.items()}, elapsed


class FloatGraph:
    def __init__(self, path, threads):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.graph = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        self.names = [node.name for node in self.graph.get_outputs()]

    def __call__(self, inputs):
        x = {k: rgb_nchw(v) / np.float32(255) if k == "images"
             else np.ascontiguousarray(v.transpose(0, 3, 1, 2)) for k, v in inputs.items()}
        start = perf_counter()
        values = self.graph.run(None, x)
        return dict(zip(self.names, values)), (perf_counter() - start) * 1000


def forward(image, visual, regression, dynamic):
    started = perf_counter()
    out, feature_ms = visual({"images": image})
    cpu_start = perf_counter()
    logits, gates = zip(*(d(out[f"feat_{s}"], out[f"embed_{s}"], out[f"global_{s}"])
                          for d, s in zip(dynamic, STRIDES)))
    dynamic_ms = (perf_counter() - cpu_start) * 1000
    dist, regression_ms = regression({f"gate_{s}": gate for s, gate in zip(STRIDES, gates)})
    distances = [integral(dist[f"dist_{s}"]) for s in STRIDES]
    return logits, distances, {
        "visual_ms": feature_ms, "dynamic_ms": dynamic_ms, "regression_ms": regression_ms,
        "forward_ms": (perf_counter() - started) * 1000,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=("float", "bpu"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--visual", type=Path, required=True)
    parser.add_argument("--regression", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    manifest = json.loads((args.data / "deployment-sample.json").read_text())
    images = manifest["test"][:args.limit]
    assert len(images) > 0
    if args.backend == "bpu":
        visual, regression = BoardGraph(args.visual), BoardGraph(args.regression)
    else:
        visual, regression = FloatGraph(args.visual, args.threads), FloatGraph(args.regression, args.threads)
    with np.load(args.bank, allow_pickle=False) as bank:
        dynamic = [DynamicLevel(bank, stride) for stride in STRIDES]

    rows = []
    for row in images:
        filename = row["file_name"]
        original = cv2.imread(str(args.data / "images/test" / filename))
        if original is None:
            raise ValueError(f"Cannot read {filename}")
        image, transform = preprocess(original)
        if not rows:
            forward(image, visual, regression, dynamic)
        logits, distances, timings = forward(image, visual, regression, dynamic)
        detections = decode(logits, distances, transform, original.shape, conf=args.conf)
        rows.append({"id": row["id"], "file_name": filename, "detections": detections, **timings})
        best = detections[0] if detections else {}
        print(f"{filename} {len(detections)} boxes, top={best.get('cls')}/{best.get('score', 0):.4f}, "
              f"forward={timings['forward_ms']:.1f} ms / dynamic={timings['dynamic_ms']:.1f} ms", flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(rows, allow_nan=False, indent=2) + "\n")
    print(f"Wrote {len(rows)} result rows")


if __name__ == "__main__":
    main()
