"""Export and calibrate the fixed-vocabulary SDDF-S prototype projection."""
import json
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import yaml
from onnx import TensorProto, helper, numpy_helper

from dynamic_head import normalize
from vision_io import STRIDES, preprocess, rgb_nchw
from export_sddf import SCALE


ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "accelerated/projection"
DATA = ROOT / "downloads/ovcod"


def export():
    inputs, outputs, weights, nodes = [], [], [], []
    with np.load(ROOT / f"board-assets/sddf-{SCALE}-ovcod-text-bank.npz") as bank:
        for stride in STRIDES:
            prototypes = bank[f"prototypes_{stride}"]
            size = 640 // stride
            weight = prototypes.reshape(-1, prototypes.shape[-1], 1, 1).copy()
            input_name, output_name = f"embed_{stride}", f"similarity_{stride}"
            inputs.append(helper.make_tensor_value_info(input_name, TensorProto.FLOAT, [1, weight.shape[1], size, size]))
            outputs.append(helper.make_tensor_value_info(output_name, TensorProto.FLOAT, [1, weight.shape[0], size, size]))
            weight_name = f"prototypes_{stride}"
            weights.append(numpy_helper.from_array(weight, weight_name))
            nodes.append(helper.make_node("Conv", [input_name, weight_name], [output_name],
                                          name=output_name, kernel_shape=[1, 1]))
    graph = helper.make_graph(nodes, f"sddf_{SCALE}_projection", inputs, outputs, weights)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)], ir_version=7)
    onnx.checker.check_model(model)
    onnx.save(model, BUILD / f"sddf-{SCALE}-projection.onnx")


def calibrate():
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    visual = ort.InferenceSession(str(ROOT / f"onnx/sddf-{SCALE}-visual.onnx"),
                                  sess_options=options, providers=["CPUExecutionProvider"])
    names = [f"embed_{stride}" for stride in STRIDES]
    folders = [BUILD / "cal" / name for name in names]
    for folder in folders:
        folder.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    images = json.loads((DATA / "deployment-sample.json").read_text())["train"]
    for index, row in enumerate(images, 1):
        source = cv2.imread(str(DATA / "images/train" / row["file_name"]))
        image, _ = preprocess(source)
        embeddings = visual.run(names, {"images": rgb_nchw(image) / np.float32(255)})
        for embedding, folder in zip(embeddings, folders):
            if embedding.shape[1] == 512:
                embedding = embedding.transpose(0, 2, 3, 1)
            value = normalize(np.ascontiguousarray(embedding))
            np.ascontiguousarray(value.transpose(0, 3, 1, 2)).tofile(folder / f"{index:03}.float32")
        if index % 12 == 0:
            print(f"Calibrated inputs {index}/{len(images)}", flush=True)


def write_config():
    config = yaml.safe_load((ROOT / "build/regression/mapper.yaml").read_text())
    config["model_parameters"].update(
        onnx_model=str(BUILD / f"sddf-{SCALE}-projection.onnx"),
        output_model_file_prefix=f"sddf-{SCALE}-projection",
    )
    config["input_parameters"]["input_name"] = ";".join(f"embed_{s}" for s in STRIDES)
    config["calibration_parameters"]["cal_data_dir"] = ";".join(str(BUILD / "cal" / f"embed_{s}") for s in STRIDES)
    (BUILD / "mapper.yaml").write_text(yaml.safe_dump(config, sort_keys=False))


if __name__ == "__main__":
    export()
    write_config()
    calibrate()
