"""Build RDK X5 DOSOD weights from SDDF's evaluation class prompts."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import onnx
import torch
import yaml

WORK = Path(__file__).resolve().parent
ROOT = WORK.parent
SOURCE = WORK / "DOSOD"
sys.path[:0] = [str(SOURCE), str(SOURCE / "deploy")]

from easydeploy.model import DeployModel, MMYOLOBackend
from mmengine.config import Config, ConfigDict
from mmengine.registry import init_default_scope
from mmyolo.registry import MODELS
from tools.reparameterize_dosod import reparameterize_head


def evaluation_labels():
    names = json.loads((ROOT / "web/labels.json").read_text(encoding="utf-8"))
    bank = json.loads((ROOT / "downloads/ovcod/texts/generated_class_texts_id.json").read_text(encoding="utf-8"))
    assert [bank[str(i)][0] for i in range(len(names))] == names
    return names


def export(scale, names):
    weights = WORK / "weights" / f"dosod_mlp3x_{scale}.pth"
    cfg_root = SOURCE / "configs/dosod"
    source_cfg = Config.fromfile(str(cfg_root / f"dosod_mlp3x_{scale}_100e_1x8gpus_obj365v1_goldg_train_lvis_minival.py"))
    source_cfg.model.backbone_text.model_name = str(WORK / "clip")
    # Keep the 87 class prototype vectors specific to each DOSOD checkpoint.
    print(f"Encoding {len(names)} texts with DOSOD-{scale.upper()}", flush=True)
    init_default_scope("mmyolo")
    model = MODELS.build(source_cfg.model).eval()
    checkpoint = torch.load(str(weights), map_location="cpu")
    weights_state = checkpoint["state_dict"]
    # The released checkpoints include a DFL projection module which this
    # source version computes from its fixed bin index buffer.
    known_extra = {"bbox_head.head_module.proj_conv.weight"}
    missing, extra = model.load_state_dict(weights_state, strict=False)
    if missing or set(extra) - known_extra:
        raise ValueError(f"Checkpoint mismatch: missing {missing}, unexpected {extra}")
    del checkpoint, weights_state
    with torch.inference_mode():
        text = model.backbone_text([names], enable_assertion=False)
        vectors = model.bbox_head.head_module.forward_text(text)[0]
    state = {
        key: value
        for key, value in model.state_dict().items()
        if "backbone_text" not in key and "text_mlp" not in key
    }
    del model
    state = reparameterize_head(state, vectors)
    config = Config.fromfile(str(cfg_root / f"rep_dosod_mlp3x_{scale}_d-robotics.py"))
    config.model.bbox_head.head_module.num_classes = len(names)
    rep_model = MODELS.build(config.model).eval()
    # The deployment graph uses a fixed DFL projection convolution [0...15].
    for key in known_extra:
        state[key] = rep_model.state_dict()[key]
    rep_model.load_state_dict(state)
    deployed = DeployModel(
        baseModel=rep_model,
        backend=MMYOLOBackend.ONNXRUNTIME,
        postprocess_cfg=ConfigDict(pre_top_k=1000, keep_top_k=100, iou_threshold=0.65, score_threshold=0.25),
        with_nms=False,
        without_bbox_decoder=False,
    ).eval()

    graph_path = WORK / f"dosod-{scale}-ovcod87.onnx"
    temp = graph_path.with_suffix(".onnx.part")
    tensor = torch.zeros(1, 3, 640, 640)
    with torch.no_grad():
        print(f"Exporting {graph_path.name}", flush=True)
        torch.onnx.export(deployed, tensor, str(temp), input_names=["images"],
                          output_names=["scores", "boxes"], opset_version=11)
    exported = onnx.load(str(temp))
    onnx.checker.check_model(exported)
    shapes = [
        [dimension.dim_value for dimension in output.type.tensor_type.shape.dim]
        for output in exported.graph.output
    ]
    assert shapes == [[1, 8400, len(names)], [1, 8400, 4]], shapes
    print("ONNX outputs", shapes, Counter(node.op_type for node in exported.graph.node), flush=True)
    temp.replace(graph_path)


def prepare_calibration():
    destination = WORK / "calibration"
    destination.mkdir(exist_ok=True)
    # Same OVCOD-D train images as the existing SDDF quick deployment sample.
    data = ROOT / "downloads/ovcod"
    samples = json.loads((data / "deployment-sample.json").read_text(encoding="utf-8"))["train"]
    assert len(samples) >= 20
    for index, sample in enumerate(samples):
        target = destination / f"{index:03d}.rgbchw"
        if target.exists() and target.stat().st_size == 3 * 640 * 640 * 4:
            continue
        frame = cv2.imread(str(data / "images/train" / sample["file_name"]))
        if frame is None:
            raise FileNotFoundError(sample["file_name"])
        height, width = frame.shape[:2]
        scale = 640 / max(height, width)
        out_width, out_height = (max(1, int(length * scale)) for length in (width, height))
        resized = cv2.resize(frame, (out_width, out_height))
        padded = np.zeros((640, 640, 3), dtype=np.uint8)
        padded[:out_height, :out_width] = resized[:, :, ::-1]
        padded.transpose(2, 0, 1).astype(np.float32).tofile(target)


def recipe(scale):
    config_file = SOURCE / f"ai_toolchain/x5/con_DOSOD_{scale.upper()}_int8.yaml"
    config = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    path = "/workspace/ovcod-baselines"
    config["model_parameters"].update(
        onnx_model=f"{path}/dosod-{scale}-ovcod87.onnx",
        output_model_file_prefix=f"dosod-{scale}-ovcod87-int8",
        working_dir=f"{path}/compiled-{scale}",
    )
    config["calibration_parameters"]["cal_data_dir"] = f"{path}/calibration"
    config["compiler_parameters"]["jobs"] = 2
    (WORK / f"mapper-{scale}.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scale", choices=["s", "m", "l"])
    args = parser.parse_args()
    torch.set_num_threads(4)
    names = evaluation_labels()
    prepare_calibration()
    export(args.scale, names)
    recipe(args.scale)


if __name__ == "__main__":
    main()
