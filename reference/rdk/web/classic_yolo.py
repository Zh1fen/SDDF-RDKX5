
"""RDK X5 COCO detectors with YOLOv5 anchors or YOLOv8-style DFL heads."""
import json
from pathlib import Path
from time import perf_counter

import cv2
from hbm_runtime import HB_HBMRuntime
import numpy as np

from baselines import DOSOD_DIR, SIZE, to_nv12
from run_batch import output_float
from vision_io import STRIDES, integral, sigmoid

MODEL_DIR = Path("/opt/hobot/model/x5/basic")
COCO_LABELS = DOSOD_DIR / "offline_vocabulary.json"
CLASSIC_MODELS = {
    "yolov5s": ("YOLOv5s", MODEL_DIR / "yolov5s_v7_640x640_nv12.bin"),
    "yolov8n": ("YOLOv8n", MODEL_DIR / "yolov8_640x640_nv12.bin"),
    "yolo11m": ("YOLO11m", MODEL_DIR / "yolo11m_detect_bayese_640x640_nv12_modified.bin"),
    "yolo12n": ("YOLO12n", MODEL_DIR / "yolov12n_detect_bayese_640x640_nv12_modified.bin"),
}
ANCHORS_V5 = np.float32([
    [(10, 13), (16, 30), (33, 23)],
    [(30, 61), (62, 45), (59, 119)],
    [(116, 90), (156, 198), (373, 326)],
])


def letterbox(image):
    height, width = image.shape[:2]
    ratio = SIZE / max(width, height)
    out_width, out_height = (max(1, int(length * ratio)) for length in (width, height))
    resized = cv2.resize(image, (out_width, out_height))
    left, top = (SIZE - out_width) // 2, (SIZE - out_height) // 2
    padded = cv2.copyMakeBorder(
        resized, top, SIZE - out_height - top, left, SIZE - out_width - left,
        cv2.BORDER_CONSTANT, value=(127, 127, 127),
    )
    return padded, (out_width / width, out_height / height, left, top)


def decode_v5(outputs, confidence):
    for stride, anchors in zip(STRIDES, ANCHORS_V5):
        side = SIZE // stride
        grid = outputs[(side, 255)][0].reshape(side, side, 3, 85)
        logits = grid[..., 5:]
        classes = logits.argmax(axis=-1)
        scores = sigmoid(grid[..., 4]) * sigmoid(logits.max(axis=-1))
        row, col, anchor = np.where(scores > confidence)
        offsets = sigmoid(grid[row, col, anchor, :4])
        center = (2 * offsets[:, :2] - 0.5 + np.column_stack((col, row))) * stride
        half_wh = (2 * offsets[:, 2:]) ** 2 * anchors[anchor] * 0.5
        boxes = np.column_stack((center - half_wh, center + half_wh))
        yield boxes, scores[row, col, anchor], classes[row, col, anchor]


def decode_dfl(outputs, confidence):
    for stride in STRIDES:
        side = SIZE // stride
        logits = outputs[(side, 80)][0]
        classes = logits.argmax(axis=-1)
        scores = sigmoid(logits.max(axis=-1))
        row, col = np.where(scores > confidence)
        centers = np.column_stack((col + 0.5, row + 0.5))
        distances = integral(outputs[(side, 64)][0, row, col])
        boxes = np.column_stack((centers - distances[:, :2], centers + distances[:, 2:])) * stride
        yield boxes, scores[row, col], classes[row, col]


def detections(levels, transform, image_shape, iou):
    boxes, scores, classes = (np.concatenate(arrays) for arrays in zip(*levels))
    if not len(boxes):
        return []
    xywh = boxes.copy()
    xywh[:, 2:] -= xywh[:, :2]
    # Offset classes so the same NMS call keeps boxes from different classes independent.
    xywh[:, :2] += classes[:, None] * (boxes.max() - boxes.min() + 1)
    keep = np.asarray(cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), 0.0, iou), dtype=int).reshape(-1)
    sx, sy, left, top = transform
    height, width = image_shape[:2]
    boxes[:, 0::2] = ((boxes[:, 0::2] - left) / sx).clip(0, width)
    boxes[:, 1::2] = ((boxes[:, 1::2] - top) / sy).clip(0, height)
    return [
        {"cls": int(classes[i]), "score": float(scores[i]), "xyxy": boxes[i].tolist()}
        for i in keep
        if boxes[i, 2] > boxes[i, 0] and boxes[i, 3] > boxes[i, 1]
    ][:300]


class ClassicDetector:
    def __init__(self, model_id):
        _, path = CLASSIC_MODELS[model_id]
        self.runtime = HB_HBMRuntime(str(path))
        self.name, = self.runtime.model_names
        self.input_name, = self.runtime.input_names[self.name]
        self.quants = self.runtime.output_quants[self.name]
        output_shapes = self.runtime.output_shapes[self.name]
        self.output_heads = {(shape[1], shape[-1]): name for name, shape in output_shapes.items()}
        is_v5 = model_id == "yolov5s"
        self.decode = decode_v5 if is_v5 else decode_dfl
        self.iou = 0.45 if is_v5 else 0.7
        channels = (255,) if is_v5 else (80, 64)
        expected = {(SIZE // stride, count) for stride in STRIDES for count in channels}
        if self.output_heads.keys() != expected:
            raise ValueError(f"Unexpected output shapes for {model_id}: {output_shapes}")
        labels = json.loads(COCO_LABELS.read_text(encoding="utf-8"))
        self.labels = tuple(name for (name,) in labels)

    def detect(self, image, confidence):
        padded, transform = letterbox(image)
        nv12 = to_nv12(padded)
        started = perf_counter()
        raw = self.runtime.run({self.name: {self.input_name: nv12}})[self.name]
        model_ms = (perf_counter() - started) * 1000
        outputs = {head: output_float(raw[name], self.quants[name]) for head, name in self.output_heads.items()}
        return detections(self.decode(outputs, confidence), transform, image.shape, self.iou), model_ms

