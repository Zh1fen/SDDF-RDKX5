
"""Evaluate the released SDDF checkpoints with the deployment evaluation protocol."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import torch
from mmengine.config import Config
from mmengine.registry import init_default_scope
from transformers import CLIPTextModelWithProjection

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "repo"
DATA = ROOT / "downloads/ovcod"
sys.path[:0] = [str(REPO), str(ROOT / "deploy")]

from vision_io import decode_sparse, preprocess, rgb_nchw

def load_model(scale, device):
    from mmyolo.registry import MODELS
    from yolo_world.datasets.transformers.mm_transforms import LoadText
    from yolo_world.hooks.subtext_inject_hook import SubTextBankInjectHook

    cfg = Config.fromfile(REPO / f"configs/sddf/sddf_yolov8_{scale}_ovcod_d.py")
    init_default_scope("mmyolo")
    cfg.model.backbone_text.model_name = str(ROOT / "downloads/clip-tokenizer")

    # The release includes the CLIP weights. Build the module offline first.
    with patch.object(CLIPTextModelWithProjection, "from_pretrained",
                      side_effect=lambda model_name, config: CLIPTextModelWithProjection(config)):
        model = MODELS.build(cfg.model)
    weights_dir = ROOT if scale == "s" else ROOT / f"sddf-{scale}-quant/export"
    checkpoint_path = weights_dir / f"downloads/sddf-{scale}.pth"
    checkpoint = torch.load(str(checkpoint_path), mmap=True, weights_only=False, map_location="cpu")
    incompatible = model.load_state_dict(checkpoint["state_dict"], strict=False)
    missing = [key for key in incompatible.missing_keys if not key.endswith(".position_ids")]
    extra = [key for key in incompatible.unexpected_keys if not key.endswith(".position_ids")]
    if missing or extra:
        raise ValueError(f"{checkpoint_path.name}: missing={missing}, unexpected={extra}")
    del checkpoint
    model = model.eval().float()

    # Construct the fixed vocabulary on CPU, as during ONNX export.
    text_path = DATA / "texts/generated_class_texts_id.json"
    hook = SubTextBankInjectHook(str(text_path), align_to_dataset=False, log_summary=False)
    texts = hook._load_class_texts(None)
    if list(texts) != [str(i) for i in range(87)]:
        raise ValueError("OVCOD-D prompt order differs from numeric class IDs")
    with torch.no_grad():
        hook._encode_and_inject(SimpleNamespace(model=model), texts)
        prompts = LoadText()({"texts": json.loads(text_path.read_text())})["texts"]
        model.text_feats = model.backbone_text([prompts]).to(device)
    model.to(device)
    # These runtime caches are plain attributes, so model.to does not move them.
    for layer in model.bbox_head.head_module.cls_contrasts:
        layer._sub_text_feats_raw = layer._sub_text_feats_raw.to(device)
        layer._sub_text_mask = layer._sub_text_mask.to(device)
    return model

def as_nhwc(tensors):
    return [x.detach().permute(0, 2, 3, 1).contiguous().cpu().numpy() for x in tensors]

def prediction_row(image_id, logits, distributions, transform, shape):
    detections = decode_sparse(logits, distributions, transform, shape, conf=0.001)
    return json.dumps({"id": image_id, "detections": detections},
                      separators=(",", ":"), allow_nan=False) + "\n"

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scale", choices=("s", "m", "l"))
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cv2.setNumThreads(1)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("This environment cannot access CUDA")
    os.environ["HF_HUB_OFFLINE"] = "1"
    print(f"PyTorch {torch.__version__} on {torch.cuda.get_device_name() if args.device == 'cuda' else 'CPU'}",
          flush=True)
    model = load_model(args.scale, device)
    print(f"Loaded SDDF-{args.scale.upper()} checkpoint and 87 prompts", flush=True)
    images = json.loads((DATA / "annotations/test.json").read_text())["images"][:args.limit]
    if not images:
        raise ValueError("No evaluation images selected")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(".partial.gz")
    distributions = []

    # Observe the native regression tensors before DFL to share the exact ONNX decoder.
    def capture_regression(_module, _inputs, output):
        distributions.append(output)

    hooks = [layer.register_forward_hook(capture_regression)
             for layer in model.bbox_head.head_module.reg_preds]
    pending = deque()
    start = perf_counter()
    try:
        with torch.inference_mode(), gzip.open(partial, "wt", compresslevel=1) as output:
            with ThreadPoolExecutor(max_workers=2) as pool:
                for index, row in enumerate(images, start=1):
                    path = DATA / "images/test" / row["file_name"]
                    original = cv2.imread(str(path))
                    if original is None:
                        raise ValueError(f"Cannot read {path}")
                    padded, transform = preprocess(original)
                    rgb = torch.from_numpy(rgb_nchw(padded) / 255.0).to(device)
                    distributions.clear()
                    logits, _ = model(rgb, mode="tensor")
                    if len(distributions) != len(logits) or logits[0].shape[1] != 87:
                        raise ValueError("Unexpected native detector outputs")
                    pending.append(pool.submit(prediction_row, row["id"], as_nhwc(logits),
                                               as_nhwc(distributions), transform, original.shape))
                    if len(pending) >= 3:
                        output.write(pending.popleft().result())
                    if index % 100 == 0 or index == len(images):
                        print(f"{index}/{len(images)} images in {perf_counter() - start:.1f}s", flush=True)
                while pending:
                    output.write(pending.popleft().result())
        partial.replace(args.output)
    finally:
        for handle in hooks:
            handle.remove()

if __name__ == "__main__":
    main()

