"""Export SDDF graph partitions with the official OVCOD-D prompt bank."""
import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import onnx
import torch
from torch import nn
import torch.nn.functional as F
from mmengine.config import Config
from mmengine.registry import init_default_scope
from transformers import CLIPTextModelWithProjection

from dynamic_head import DynamicLevel
from vision_io import SIZE, STRIDES, integral, preprocess, rgb_nchw

ROOT = Path(__file__).resolve().parents[1]
SCALE = os.environ.get("SDDF_SCALE", "s")
if SCALE not in ("s", "m", "l"):
    raise ValueError(f"Unsupported SDDF scale: {SCALE}")
REPO = ROOT / "repo"
DATA = ROOT / "downloads/ovcod"
MODELS = ROOT / "onnx"
ASSETS = ROOT / "board-assets"
sys.path.insert(0, str(REPO))


class VisualModel(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.backbone = model.backbone
        self.neck = model.neck
        self.embeddings = model.bbox_head.head_module.cls_preds
        self.projections = model.bbox_head.head_module.global_img_projs

    def forward(self, images):
        features = self.neck(self.backbone(images))
        outputs = []
        for feature, embed, project in zip(features, self.embeddings, self.projections):
            average = F.adaptive_avg_pool2d(feature, 1)
            global_image = F.conv2d(average, project.weight[:, :, None, None], project.bias)
            outputs.extend((feature.permute(0, 2, 3, 1).contiguous(),
                            embed(feature).permute(0, 2, 3, 1).contiguous(),
                            global_image.permute(0, 2, 3, 1).contiguous()))
        return tuple(outputs)


class RegressionModel(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.box_heads = model.bbox_head.head_module.reg_preds

    def forward(self, feature8, feature16, feature32):
        return tuple(head(feature).permute(0, 2, 3, 1).contiguous()
                     for head, feature in zip(self.box_heads, (feature8, feature16, feature32)))


def load_model():
    from mmyolo.registry import MODELS as registry
    from yolo_world.hooks.subtext_inject_hook import SubTextBankInjectHook
    from yolo_world.datasets.transformers.mm_transforms import LoadText

    cfg = Config.fromfile(REPO / f"configs/sddf/sddf_yolov8_{SCALE}_ovcod_d.py")
    init_default_scope("mmyolo")
    cfg.model.backbone_text.model_name = str(ROOT / "downloads/clip-tokenizer")
    # The released checkpoint already contains CLIP weights.
    with patch.object(CLIPTextModelWithProjection, "from_pretrained",
                      side_effect=lambda model_name, config: CLIPTextModelWithProjection(config)):
        model = registry.build(cfg.model)
    checkpoint_path = os.environ.get("SDDF_CHECKPOINT") or ROOT / f"downloads/sddf-{SCALE}.pth"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False, mmap=True)
    state = checkpoint["state_dict"]
    incompatible = model.load_state_dict(state, strict=False)
    missing = [key for key in incompatible.missing_keys if not key.endswith(".position_ids")]
    extra = [key for key in incompatible.unexpected_keys if not key.endswith(".position_ids")]
    if missing or extra:
        raise RuntimeError(f"Checkpoint mismatch: missing={missing}, unexpected={extra}")
    print(f"Loaded {len(state)} state entries from {checkpoint_path}; eval score threshold {model.bbox_head.test_cfg.score_thr}", flush=True)
    del checkpoint, state
    model.eval()
    descriptions = DATA / "texts/generated_class_texts_id.json"
    hook = SubTextBankInjectHook(str(descriptions), align_to_dataset=False, log_summary=False)
    bank_texts = hook._load_class_texts(None)
    if list(bank_texts) != [str(i) for i in range(87)]:
        raise ValueError("OVCOD-D prompt bank order differs from the released numeric categories")
    hook._encode_and_inject(SimpleNamespace(model=model), bank_texts)
    prompts = LoadText()({"texts": json.loads(descriptions.read_text())})["texts"]
    coarse = model.backbone_text([prompts])
    return model, coarse


def save_bank(head, filename):
    bank = {}
    for stride, contrast, gate in zip(STRIDES, head.cls_contrasts, head.gate_convs_glu):
        proto = contrast._project_sub_text(contrast._sub_text_feats_raw)
        prototypes = proto / proto.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        values = {
            "prototypes": prototypes, "mask": contrast._sub_text_mask,
            "tau": contrast.imp_logit_scale.clamp(-10, 10).exp(),
            "scale": contrast.logit_scale.clamp(-10, 10).exp(), "bias": contrast.bias,
            "gate_w": gate.weight.reshape(-1), "gate_b": gate.bias,
            "d_temp": torch.tensor(head.sfglu_d_temp),
        }
        if not values["mask"].any(-1).all():
            raise ValueError("Every OVCOD-D category must have a valid prototype")
        bank.update({f"{key}_{stride}": value.detach().cpu().numpy() for key, value in values.items()})
    np.savez(filename, **bank)
    return bank


def export(model, inputs, path, input_names, output_names):
    if path.exists():
        onnx.checker.check_model(str(path))
        print(f"Reusing verified {path.name}", flush=True)
        return
    temporary = path.with_suffix(".export.onnx")
    torch.onnx.export(model, inputs, str(temporary), input_names=input_names,
                      output_names=output_names, do_constant_folding=True, opset_version=11)
    onnx.checker.check_model(str(temporary))
    temporary.replace(path)
    print(f"Exported {path.name}", flush=True)


def gated_inputs(output, dynamic):
    values = [level(*(part.numpy() for part in output[3 * i:3 * i + 3]))
              for i, level in enumerate(dynamic)]
    logits, gated = zip(*values)
    return logits, gated


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args()
    MODELS.mkdir(exist_ok=True)
    ASSETS.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    manifest = json.loads((DATA / "deployment-sample.json").read_text())
    model, coarse = load_model()
    head = model.bbox_head.head_module
    bank = save_bank(head, ASSETS / f"sddf-{SCALE}-ovcod-text-bank.npz")
    dynamic = [DynamicLevel(bank, stride) for stride in STRIDES]
    visual, regression = VisualModel(model).eval(), RegressionModel(model).eval()

    visual_names = [f"{kind}_{s}" for s in STRIDES for kind in ("feat", "embed", "global")]
    gate_names = [f"gate_{s}" for s in STRIDES]
    box_names = [f"dist_{s}" for s in STRIDES]
    example = torch.zeros(1, 3, SIZE, SIZE)
    export(visual, (example,), MODELS / f"sddf-{SCALE}-visual.onnx", ["images"], visual_names)
    gate_examples = tuple(torch.zeros(1, c, SIZE // s, SIZE // s)
                          for c, s in zip(head.in_channels, STRIDES))
    export(regression, gate_examples, MODELS / f"sddf-{SCALE}-regression.onnx", gate_names, box_names)
    if args.export_only:
        return

    # Differential check against the unmodified SDDF model, with the full
    # sub-description bank and the released checkpoint loaded in both paths.
    for row in manifest["test"][:3]:
        image = cv2.imread(str(DATA / "images/test" / row["file_name"]))
        rgb = torch.from_numpy(rgb_nchw(preprocess(image)[0]) / 255.0)
        features = model.neck(model.backbone(rgb))
        ref_logits, ref_boxes = head(features, coarse)
        logits, gated = gated_inputs(visual(rgb), dynamic)
        reg_inputs = tuple(torch.from_numpy(x.transpose(0, 3, 1, 2).copy()) for x in gated)
        pred = regression(*reg_inputs)
        for i, stride in enumerate(STRIDES):
            np.testing.assert_allclose(logits[i], ref_logits[i].permute(0, 2, 3, 1).numpy(), atol=2e-4, rtol=2e-4)
            np.testing.assert_allclose(integral(pred[i].numpy()), ref_boxes[i].permute(0, 2, 3, 1).numpy(), atol=3e-4, rtol=2e-4)
        print(f"Float split agrees with native SDDF on {row['file_name']}", flush=True)

    path = ROOT / "cal"
    for name in ["rgb", *gate_names]:
        (path / name).mkdir(parents=True, exist_ok=True)
    for count, row in enumerate(manifest["train"], start=1):
        image = cv2.imread(str(DATA / "images/train" / row["file_name"]))
        data = rgb_nchw(preprocess(image)[0])
        data.tofile(path / "rgb" / f"{count:03d}.rgbchw")
        _, gated = gated_inputs(visual(torch.from_numpy(data / 255)), dynamic)
        for name, feature in zip(gate_names, gated):
            np.ascontiguousarray(feature.transpose(0, 3, 1, 2)).tofile(path / name / f"{count:03d}.float32")
        if count % 8 == 0:
            print(f"Prepared calibration {count}/{len(manifest['train'])}", flush=True)


if __name__ == "__main__":
    with torch.no_grad():
        main()
