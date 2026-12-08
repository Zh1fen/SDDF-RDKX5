"""Adapters for the RDK X5 Python YOLO-World and TROS DOSOD examples."""
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import cv2
from hbm_runtime import HB_HBMRuntime
import numpy as np

from run_batch import output_float

YOLO_WORLD_DIR = Path("/app/pydev_demo/05_open_instance_seg_sample/01_yolo_world")
DOSOD_DIR = Path("/opt/tros/humble/lib/hobot_dosod/config")
YOLO_WORLD_EMBEDDINGS = Path(__file__).with_name("yolo-world-ovcod87-embeddings.json")
SIZE = 640
WEB_MODELS = Path(__file__).resolve().parents[1] / "models"


@dataclass(frozen=True)
class Baseline:
    model: Path
    iou: float
    embeddings: Path | None = None

    @property
    def assets(self):
        if self.embeddings is not None:
            return self.model, self.embeddings
        return (self.model,)


BASELINES = {
    "yolo-world": Baseline(
        YOLO_WORLD_DIR / "yolo_world.bin",
        iou=0.45,
        embeddings=YOLO_WORLD_EMBEDDINGS,
    ),
    **{
        f"dosod-{scale}": Baseline(
            WEB_MODELS / f"dosod-{scale}-ovcod87-int8.bin",
            iou=0.5,
        )
        for scale in ("s", "m", "l")
    },
}


def to_nv12(image):
    # Match TROS ImageProc::BGRToNv12 (I420 with interleaved chroma).
    i420 = cv2.cvtColor(image, cv2.COLOR_BGR2YUV_I420).ravel()
    y_size = SIZE * SIZE
    u, v = i420[y_size:].reshape(2, -1)
    nv12 = np.empty_like(i420)
    nv12[:y_size] = i420[:y_size]
    nv12[y_size::2] = u
    nv12[y_size + 1::2] = v
    return nv12


class BaselineDetector:
    def __init__(self, config, labels):
        self.config = config
        self.labels = tuple(labels)
        self.runtime = HB_HBMRuntime(str(config.model))
        self.name, = self.runtime.model_names
        self.quants = self.runtime.output_quants[self.name]
        outputs = self.runtime.output_shapes[self.name]
        num_anchors = int(np.prod(outputs["boxes"])) // 4
        score_width = int(np.prod(outputs["scores"])) // num_anchors
        self.embedding_batches = []
        if config.embeddings is not None:
            files = json.loads(config.embeddings.read_text(encoding="utf-8"))
            shape = self.runtime.input_shapes[self.name]["vocab_embeddings"]
            prompt_count = shape[1]
            if tuple(files) != self.labels or prompt_count != score_width:
                raise ValueError("YOLO-World embeddings do not match the OVCOD-D prompts or BIN")
            self.prompt_shape = shape
            vectors = np.asarray(list(files.values()), dtype=np.float32)
            self.embedding_batches = self.batch_embeddings(vectors)
        elif score_width != len(self.labels):
            raise ValueError(f"DOSOD BIN returned {score_width} classes for {len(self.labels)} OVCOD-D prompts")

    def batch_embeddings(self, vectors):
        capacity = self.prompt_shape[1]
        batches = []
        for offset in range(0, len(vectors), capacity):
            batch = vectors[offset:offset + capacity]
            count = len(batch)
            if count < capacity:
                batch = np.pad(batch, ((0, capacity - count), (0, 0)), mode="edge")
            batches.append((offset, count, batch.reshape(self.prompt_shape)))
        return batches

    def forward(self, inputs, count):
        started = perf_counter()
        outputs = self.runtime.run({self.name: inputs})[self.name]
        model_ms = (perf_counter() - started) * 1000
        boxes = output_float(outputs["boxes"], self.quants["boxes"]).reshape(-1, 4)
        scores = output_float(outputs["scores"], self.quants["scores"]).reshape(len(boxes), -1)[:, :count]
        classes = scores.argmax(axis=1)
        return scores[np.arange(len(classes)), classes], boxes, classes, model_ms

    def detect(self, image, confidence, embeddings=None):
        height, width = image.shape[:2]
        ratio = SIZE / max(width, height)
        # YOLO-World rounds the scaled shape, while the DOSOD example truncates it.
        resize = round if self.config.embeddings is not None else int
        scaled_width, scaled_height = (max(1, resize(length * ratio)) for length in (width, height))
        resized = cv2.resize(image, (scaled_width, scaled_height))
        padded = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
        padded[:scaled_height, :scaled_width] = resized
        if self.config.embeddings is not None:
            rgb = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
            batches = self.embedding_batches if embeddings is None else self.batch_embeddings(embeddings)
            scores, boxes, classes, model_ms = self.run_prompt_batches(rgb, batches)
        else:
            scores, boxes, classes, model_ms = self.forward({"images": to_nv12(padded)}, len(self.labels))
        return self.decode(scores, boxes, classes, image.shape, scaled_width, scaled_height, confidence), model_ms

    def run_prompt_batches(self, rgb, batches):
        scores, boxes, classes, duration = [], [], [], 0.0
        for offset, count, embeddings in batches:
            score, box, cls, elapsed = self.forward({"images": rgb, "vocab_embeddings": embeddings}, count)
            scores.append(score)
            boxes.append(box)
            classes.append(cls + offset)
            duration += elapsed
        scores = np.stack(scores)
        best = scores.argmax(axis=0)
        anchor = np.arange(len(best))
        return scores[best, anchor], np.stack(boxes)[best, anchor], np.stack(classes)[best, anchor], duration

    def decode(self, scores, boxes, classes, image_shape, scaled_width, scaled_height, confidence):
        # Apply the example's class-agnostic NMS once after combining all prompts.
        index = np.flatnonzero(scores > confidence)
        index = index[np.argsort(-scores[index], kind="stable")]
        if self.config.embeddings is None:
            index = index[:400]  # TROS DOSOD NMS candidate cap
        xywh = boxes[index].copy()
        xywh[:, 2:] -= xywh[:, :2]
        keep = cv2.dnn.NMSBoxes(xywh.tolist(), scores[index].tolist(), 0.0, self.config.iou)
        cap = 50 if self.config.embeddings is None else 300
        index = index[np.asarray(keep, dtype=int).reshape(-1)[:cap]]
        height, width = image_shape[:2]
        xyxy = boxes[index].copy()
        xyxy[:, 0::2] = (xyxy[:, 0::2] * (width / scaled_width)).clip(0, width)
        xyxy[:, 1::2] = (xyxy[:, 1::2] * (height / scaled_height)).clip(0, height)
        return [
            {"cls": int(classes[i]), "score": float(scores[i]), "xyxy": box.tolist()}
            for i, box in zip(index, xyxy)
            if box[2] > box[0] and box[3] > box[1]
        ]
