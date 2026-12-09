"""Summarize the native and real-image tests of the high-precision SDDF-S BIN."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import statistics

import numpy as np

def load(path):
    return json.loads(path.read_text(encoding="utf-8"))

def distribution(values):
    data = np.asarray(values, dtype=np.float64)
    return {
        "mean": round(float(data.mean()), 4),
        **{f"p{p}": round(float(np.percentile(data, p)), 4) for p in (50, 90, 95, 99)},
        "min": round(float(data.min()), 4), "max": round(float(data.max()), 4),
    }

def parse_native(path, threads):
    text = path.read_text()
    def number(pattern):
        return float(re.findall(pattern, text)[-1])

    assert number(r"Thread number is:\s+(\d+)") == threads
    frames = int(number(r"Frame count\s+is:\s+(\d+)"))
    assert frames == 200
    return {
        "frames": frames,
        "fps": number(r"Frame\s+rate\s+is:\s+([.\d]+) FPS"),
        "mean_request_latency_ms": number(r"Average\s+latency\s+is:\s+([.\d]+) ms"),
        "max_request_latency_ms": max(map(float, re.findall(r"thread max latency: ([.\d]+) ms", text))),
        "min_request_latency_ms": min(map(float, re.findall(r"thread min latency: ([.\d]+) ms", text))),
    }

def parse_profile(path):
    rows = {}
    with path.open(newline="") as stream:
        for row in csv.reader(stream):
            if len(row) >= 2:
                try:
                    rows[row[0]] = float(row[1])
                except ValueError:
                    continue
    assert rows["thread_num"] == 1 and rows["frame_count"] == 24
    bpu = {name: value for name, value in rows.items() if name.startswith("BPU_sddf_s_full_subgraph_")}
    assert len(bpu) == 7
    layout = sum(value for name, value in rows.items() if name.endswith("_layout_convert"))
    dequantize = sum(value for name, value in rows.items() if name.startswith("Dequantize_"))
    return {
        "scope": "Separate instrumented native run, excludes application preprocessing and postprocessing",
        "threads": 1,
        "frames": 24,
        "average_request_ms": rows["average_latency"],
        "average_bpu_inference_ms": rows["BPU_inference_time_cost"],
        "average_cpu_inference_ms": rows["CPU_inference_time_cost"],
        "average_layout_conversion_ms": layout,
        "average_dequantize_ms": dequantize,
        "average_subgraph_ms": bpu,
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("outputs", type=Path)
    args = parser.parse_args()
    root = args.benchmark
    board = root / "board"
    model_sha = "bfb35997edb35769c54e7b4484e0d429248183c363bdb962a856f8f25e5edc35"
    annotation_sha = "9f6bedd202c57f429d3ec22c0df85c6b3356aff45c8650c082cba3c97a89d555"
    start = (board / "environment-start.log").read_text()
    assert model_sha in start and annotation_sha in start
    temperature = {}
    temperature_text = "\n".join(path.read_text() for path in sorted(board.glob("environment-*.log")))
    for domain in ("CPU", "BPU", "DDR"):
        vals = list(map(float, re.findall(rf"^\s*{domain}\s*:\s*([.\d]+) \(C\)", temperature_text, re.M)))
        valid = [value for value in vals if value > 0]
        if valid:
            temperature[domain] = {
                "min_c": min(valid), "max_c": max(valid), "samples": len(valid),
                "discarded_zero_samples": len(vals) - len(valid),
            }
    summary = {
        "model": "SDDF-S high-precision O2 BIN",
        "model_sha256": model_sha,
        "device": "D-Robotics RDK X5",
        "board_test_started": start.splitlines()[0],
        "board_linux_kernel": start.splitlines()[1],
        "board_cpu_governor": start.splitlines()[4],
        "runtime": "hbm_runtime / libdnn 1.24.5",
        "input": "NV12, 640x640, OVCOD-D 87 classes",
        "temperature_snapshots": temperature,
        "reference_protocols": {
            "DOSOD_thread_benchmark": "https://arxiv.org/html/2412.14680v2#S4.SS4",
            "RDK_native_timing": "https://developer.d-robotics.cc/rdk_x_doc/en/Advanced_development/toolchain_development/intermediate/runtime_sample",
            "DOSOD_vocabulary_classes": 1203,
        },
    }
    summary["native_runtime_profile"] = parse_profile(board / "profiler.csv")
    native = summary["native_model_perf"] = {
        "tool": "hrt_model_exec perf",
        "notes": "Two runs per thread count, 200 measured requests each. One different real NV12 image held fixed within each run. Eight warmup requests before each measured process. Pre/postprocessing excluded. Concurrent request latency includes scheduler and queue time.",
        "threads": {},
    }
    for threads in (1, 2, 4, 8):
        records = [parse_native(board / f"native-{repeat}-{threads}.log", threads) for repeat in (1, 2)]
        native["threads"][threads] = {
            "mean_fps": statistics.mean(row["fps"] for row in records),
            "mean_request_latency_ms": statistics.mean(row["mean_request_latency_ms"] for row in records),
            "runs": records,
        }
    with gzip.open(board / "full-timings.gz", "rt") as stream:
        rows = list(map(json.loads, stream))
    meta = load(board / "serial-meta.json")
    assert len(rows) == len({row["id"] for row in rows}) == meta["images"] == 4354
    assert meta["reference_matches"] == sum(row["matches_reference"] for row in rows)
    stage_fields = (
        "read_ms", "preprocess_ms", "nv12_ms", "model_ms", "output_ms",
        "candidate_ms", "dfl_ms", "nms_ms", "postprocess_ms", "wall_ms",
    )
    summary["serial_full_test"] = {
        **meta, "scope": "From before image read through ready detections, excluding test serialization and evaluation",
        "fps": len(rows) * 1000 / sum(row["wall_ms"] for row in rows),
        "stage_ms": {key: distribution([row[key] for row in rows]) for key in stage_fields},
        "after_image_read_ms": distribution([row["wall_ms"] - row["read_ms"] for row in rows]),
        "slowest_frame": max(rows, key=lambda row: row["wall_ms"]),
        "frames_over_200_ms": sum(row["wall_ms"] > 200 for row in rows),
        "model_ms_p50_by_test_quartile": [
            round(statistics.median(row["model_ms"] for row in chunk), 4)
            for chunk in np.array_split(rows, 4)
        ],
    }
    concurrency = summary["complete_pipeline_concurrency"] = {
        "scope": "240 deterministic sampled OVCOD-D test images per configuration, same images for all configurations, OpenCV set to one thread. The shared configuration overlaps pre/postprocessing with other images and serializes access to a single model instance.",
        "independent_model_processes": {},
        "shared_model_threads": {},
    }
    selected_ids = None
    for route, prefix, counts in (
        ("independent_model_processes", "pipeline", (1, 2, 4, 8)),
        ("shared_model_threads", "pipeline-shared", (4, 8)),
    ):
        for workers in counts:
            trial = load(board / f"{prefix}-{workers}.json")
            assert workers == trial["workers"]
            concurrency[route][workers] = trial
            if trial.get("status") == "failed":
                assert route == "independent_model_processes" and workers == 8
                assert trial["error"] == "hbrtErrorBPUMemAllocFail"
                continue
            assert trial["images"] == trial["reference_matches"] == 240
            frames = trial.pop("frames")
            ids = {frame["id"] for frame in frames}
            if selected_ids is None:
                selected_ids = ids
            assert ids == selected_ids and len(ids) == 240
            trial["wall_ms"] = distribution([row["wall_ms"] for row in frames])
            if route == "shared_model_threads":
                trial["shared_request_wait_ms"] = distribution([row["shared_request_wait_ms"] for row in frames])
    fp32 = load(root / "../ap/sddf-s-ovcod-d-quantization-ap.json")
    ap = load(root / "current-lvis.json")
    assert (ap["annotations_sha256"], ap["images"], ap["boxes"], ap["classes"]) == (annotation_sha, 4354, 5119, 87)
    assert ap["models"]["bpu-precise"]["detections"] == meta["detections"]
    f = fp32["models"]["float-precise"]
    q = ap["models"]["bpu-precise"]
    bpu_path = board / "bpu-precise.jsonl.gz"
    with bpu_path.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == q["predictions_sha256"]

    keys = ("AP", "AP50", "AP75", "APs", "APm", "APl", "AP_base", "AP_novel")
    fixed_fp32 = load(root / "fixed-fp32.json")
    fixed_bpu = load(root / "fixed-bpu.json")
    assert fixed_fp32["input_detections"] == f["detections"]
    assert fixed_bpu["input_detections"] == q["detections"]
    summary["accuracy"] = {
        "test_images": ap["images"], "test_annotations": ap["boxes"], "categories": ap["classes"],
        "annotations_sha256": annotation_sha,
        "metric_scope": "OVCOD-D LVIS bbox AP at IoU 0.50 through 0.95",
        "numeric_units": "fractions for AP, percentage points for deltas",
        "fp32_reference_onnx": {key: f[key] for key in keys},
        "current_board": {key: q[key] for key in keys},
        "delta_points": {key: (q[key] - f[key]) * 100 for key in keys},
        "fixed_ap": {
            "scope": "OVCOD-D. Up to 10000 detections per class globally, selected from the deployment's already retained detections (up to 300 per image).",
            "fp32_reference": fixed_fp32,
            "current_board": fixed_bpu,
            "delta_ap_points": (fixed_bpu["metrics"]["AP"] - fixed_fp32["metrics"]["AP"]) * 100,
        },
        "per_class_current_board": q["per_class"],
    }
    out = args.outputs / "sddf-s-rdkx5-high-precision-benchmark.json"
    out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    fields = ["id", "file_name", "detections_count", "matches_reference", "dfl_positions", "total_positions", *stage_fields]
    with (args.outputs / "sddf-s-rdkx5-high-precision-frames.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(out)

if __name__ == "__main__":
    main()
