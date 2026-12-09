"""Compare the original PyTorch detector to the exported FP32 pipeline."""
import json

import cv2
import numpy as np
import torch

from compare import match
from export_sddf import DATA, ROOT, load_model
from vision_io import preprocess, rgb_nchw


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    images = json.loads((DATA / "deployment-sample.json").read_text())["test"]
    split_path = ROOT / "results/float.json"
    split = {row["id"]: row["detections"] for row in json.loads(split_path.read_text())}
    model, coarse = load_model()

    from mmyolo.datasets.transforms import LetterResize, YOLOv5KeepRatioResize

    resize = YOLOv5KeepRatioResize(scale=(640, 640))
    letter = LetterResize(scale=(640, 640), allow_scale_up=False, pad_val=dict(img=114))
    identical = native_boxes = split_boxes = paired = top = 0
    for row in images:
        original = cv2.imread(str(DATA / "images/test" / row["file_name"]))
        native_input = letter(resize({"img": original}))["img"]
        image, (sx, sy, left, top_pad) = preprocess(original)
        identical += int(np.array_equal(native_input, image))
        if not np.array_equal(native_input, image):
            print("Different preprocessing:", row["file_name"], flush=True)
        features = model.neck(model.backbone(torch.from_numpy(rgb_nchw(image) / 255)))
        cls, reg = model.bbox_head.head_module(features, coarse)
        meta = dict(ori_shape=original.shape[:2], scale_factor=(sx, sy),
                    pad_param=(top_pad, 0, left, 0), img_shape=image.shape[:2])
        actual, = model.bbox_head.predict_by_feat(cls, reg, batch_img_metas=[meta], rescale=True)
        native = [dict(cls=int(label), score=float(score), xyxy=box.tolist())
                  for label, score, box in zip(actual.labels, actual.scores, actual.bboxes)]
        fp = split[row["id"]]
        native_boxes += len(native)
        split_boxes += len(fp)
        paired += len(match(fp, native))
        top += int(bool(fp and native and fp[0]["cls"] == native[0]["cls"]))
    print(dict(images=len(images), identical_padded_images=identical, native_boxes=native_boxes,
               onnx_split_boxes=split_boxes, paired=paired, same_top_class=top))
    assert identical == len(images)
    assert paired >= 0.98 * min(native_boxes, split_boxes)


if __name__ == "__main__":
    main()
