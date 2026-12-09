from time import perf_counter

import cv2
import numpy as np

SIZE = 640
STRIDES = (8, 16, 32)


def preprocess(image):
    height, width = image.shape[:2]
    ratio = SIZE / max(height, width)
    shape = (max(1, int(width * ratio)), max(1, int(height * ratio)))
    resized = cv2.resize(image, shape, interpolation=cv2.INTER_AREA if ratio < 1 else cv2.INTER_LINEAR)
    width_out, height_out = shape
    left, top = (SIZE - width_out) // 2, (SIZE - height_out) // 2
    padded = cv2.copyMakeBorder(
        resized, top, SIZE - height_out - top, left, SIZE - width_out - left,
        cv2.BORDER_CONSTANT, value=(114, 114, 114),
    )
    return padded, (width_out / width, height_out / height, left, top)


def rgb_nchw(image):
    return np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)


def nv12(image):
    # The mapper's "regular" NV12 uses full-range BT.601.
    y, cr, cb = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb))
    h, w = y.shape
    uv = np.empty((h // 2, w), dtype=np.uint8)
    uv[:, 0::2] = cv2.resize(cb, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    uv[:, 1::2] = cv2.resize(cr, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    return np.concatenate((y.ravel(), uv.ravel()))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -80, 80)))


def integral(distribution):
    shape = distribution.shape[:-1]
    dfl = distribution.reshape(*shape, 4, 16)
    weights = np.exp(dfl - dfl.max(axis=-1, keepdims=True))
    return (weights @ np.arange(16, dtype=np.float32)) / weights.sum(axis=-1)


def decode(logits, distances, transform, image_shape, conf=0.10):
    boxes, scores, labels = [], [], []
    for stride, cls, dist in zip(STRIDES, logits, distances):
        score_grid = sigmoid(cls[0])
        row, col, label = np.where(score_grid > conf)
        centers = np.column_stack((col + 0.5, row + 0.5))
        offsets = dist[0, row, col]
        boxes.append(np.column_stack((centers - offsets[:, :2], centers + offsets[:, 2:])) * stride)
        scores.append(score_grid[row, col, label])
        labels.append(label)
    return _finish_detections(boxes, scores, labels, transform, image_shape, conf)


def decode_sparse(logits, distributions, transform, image_shape, conf=0.10, timing=None):
    """Decode each selected spatial position once, regardless of its class count."""
    boxes, scores, labels = [], [], []
    candidate_ms = dfl_ms = 0.0
    positions = total_positions = 0
    for stride, cls, distribution in zip(STRIDES, logits, distributions):
        start = perf_counter()
        # Sigmoid is monotonic, so a rejected maximum rejects all classes here.
        grid = cls[0]
        row, col = np.where(sigmoid(np.fmax.reduce(grid, axis=-1)) > conf)
        score_grid = sigmoid(grid[row, col])
        point, label = np.where(score_grid > conf)
        candidate_ms += (perf_counter() - start) * 1000
        grid_positions = grid.shape[0] * grid.shape[1]
        total_positions += grid_positions

        start = perf_counter()
        if distribution.flags.c_contiguous:
            offsets = integral(distribution[0, row, col])
            positions += len(row)
        else:
            # Preserve the reference reduction order on strided output buffers.
            offsets = integral(distribution)[0, row, col]
            positions += grid_positions
        dfl_ms += (perf_counter() - start) * 1000
        centers = np.column_stack((col + 0.5, row + 0.5))
        coordinates = np.column_stack((centers - offsets[:, :2], centers + offsets[:, 2:]))
        boxes.append(coordinates[point] * stride)
        scores.append(score_grid[point, label])
        labels.append(label)

    start = perf_counter()
    result = _finish_detections(boxes, scores, labels, transform, image_shape, conf, grouped=True)
    if timing is not None:
        timing.update(candidate_ms=candidate_ms, dfl_ms=dfl_ms, nms_ms=(perf_counter() - start) * 1000,
                      dfl_positions=positions, total_positions=total_positions)
    return result


def _grouped_keep(boxes, scores, labels, topk, conf):
    if not len(topk):
        return []
    # Stable grouping keeps the original score order within each class.
    order = topk[np.argsort(labels[topk], kind="stable")]
    classes = labels[order]
    bounds = np.r_[0, np.flatnonzero(classes[1:] != classes[:-1]) + 1, len(order)]
    xywh = boxes[order]
    xywh[:, 2:] -= xywh[:, :2]
    box_list = xywh.tolist()
    score_list = scores[order].tolist()
    keep = []
    for start, stop in zip(bounds[:-1], bounds[1:]):
        if stop == start + 1:
            keep.append(order[start])
            continue
        selected = cv2.dnn.NMSBoxes(box_list[start:stop], score_list[start:stop], conf, 0.7)
        keep.extend(order[start + np.asarray(selected, dtype=int).reshape(-1)])
    return keep


def _finish_detections(boxes, scores, labels, transform, image_shape, conf, grouped=False):
    boxes, scores, labels = (np.concatenate(x) for x in (boxes, scores, labels))
    sx, sy, left, top = transform
    h, w = image_shape[:2]
    boxes[:, 0::2] = (boxes[:, 0::2] - left) / sx
    boxes[:, 1::2] = (boxes[:, 1::2] - top) / sy

    topk = np.argsort(-scores, kind="stable")[:30000]
    if grouped:
        keep = _grouped_keep(boxes, scores, labels, topk, conf)
    else:
        keep = []
        for label in np.unique(labels[topk]):
            index = topk[labels[topk] == label]
            xywh = boxes[index].copy()
            xywh[:, 2:] -= xywh[:, :2]
            selected = cv2.dnn.NMSBoxes(xywh.tolist(), scores[index].tolist(), conf, 0.7)
            keep.extend(index[np.asarray(selected, dtype=int).reshape(-1)])
    keep.sort(key=lambda i: scores[i], reverse=True)
    boxes[:, 0::2] = boxes[:, 0::2].clip(0, w)
    boxes[:, 1::2] = boxes[:, 1::2].clip(0, h)
    return [{"cls": int(labels[i]), "score": float(scores[i]), "xyxy": boxes[i].tolist()} for i in keep[:300]]
