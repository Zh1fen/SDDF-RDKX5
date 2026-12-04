"""Keep the visual features and dynamic classifier in one BPU model."""
from copy import deepcopy
import json

import cv2
import numpy as np
import onnx
import yaml
from onnx import helper, numpy_helper

from dynamic_head import DynamicLevel
from export_classifier import MODEL as CLASSIFIER, BUILD_SUFFIX, DATA, EXP_DENSE, PRECISE, ROOT, USE_EXP, session
from run_optimized import spatial_gate
from vision_io import STRIDES, preprocess, rgb_nchw
from export_sddf import SCALE


BUILD = ROOT / "accelerated" / ("visual-head" + BUILD_SUFFIX)
MODEL = BUILD / f"sddf-{SCALE}-visual-head.onnx"


def export(levels):
    visual = onnx.load(ROOT / f"onnx/sddf-{SCALE}-visual.onnx")
    classifier = onnx.load(CLASSIFIER)
    ops, consts, dtype_config = [], [], {}
    for stride, level in zip(STRIDES, levels):
        def op(name, kind, *inputs, **attrs):
            name = f"{name}_{stride}"
            ops.append(helper.make_node(kind, inputs, [name], name=name, **attrs))
            return name

        def constant(name, value):
            name = f"{name}_{stride}"
            consts.append(numpy_helper.from_array(np.asarray(value, order="C"), name))
            return name

        def normalize_feature(prefix, value, min_norm=1e-6):
            square = op(prefix + "_square", "Mul", value, value)
            summed = op(prefix + "_square_norm", "ReduceSum", square, axes=[1], keepdims=1)
            eps = constant(prefix + "_epsilon", np.float32(min_norm * min_norm))
            clamped = op(prefix + "_clamped_norm", "Clip", summed, eps)
            root = op(prefix + "_norm", "Sqrt", clamped)
            if PRECISE:
                inverse = op(prefix + "_inverse_norm", "Reciprocal", root)
                normalized = op(prefix + "_normalized", "Mul", value, inverse)
                dtype_config[square] = {"OutputType": "int16"}
                dtype_config[inverse] = {"OutputType": "int16"}
            else:
                normalized = op(prefix + "_normalized", "Div", value, root)
            for name in (summed, clamped, root, normalized):
                dtype_config[name] = {"OutputType": "int16"}
            return normalized

        image_features = op("embedding_nchw", "Transpose", f"embed_{stride}", perm=[0, 3, 1, 2])
        image_unit = normalize_feature("local", image_features, 2.0 if PRECISE else 1e-6)
        global_features = op("global_nchw", "Transpose", f"global_{stride}", perm=[0, 3, 1, 2])
        if PRECISE:
            global_unit = normalize_feature("global", global_features, 0.25)
        else:
            global_unit = normalize_feature("context", normalize_feature("global", global_features))
        global_sim = op("global_sim", "Conv", global_unit, f"prototypes_{stride}", kernel_shape=[1, 1])

        for node in classifier.graph.node:
            for i, name in enumerate(node.input):
                if name == f"embed_{stride}":
                    node.input[i] = image_unit
                elif name == f"global_sim_{stride}":
                    node.input[i] = global_sim
        if not USE_EXP:
            dtype_config[f"prototype_softmax_{stride}"] = {"ON": "BPU"}
        dtype_config[f"prototype_length_{stride}"] = {"OutputType": "int16"}
        dtype_config[f"fused_cosine_{stride}"] = {"OutputType": "int16"}
        if PRECISE:
            for name in ("similarity", "global_sim", "centered", "exp_attention", "gram_projection",
                         "weighted_gram", "weighted_cos", "norm_sum", "numerator_sum", "norm_floor",
                         "norm_inverse", "classification_scaled", "logits"):
                dtype_config[f"{name}_{stride}"] = {"OutputType": "int16"}

    graph = helper.make_graph(
        list(visual.graph.node) + ops + list(classifier.graph.node),
        f"sddf_{SCALE}_visual_head",
        list(visual.graph.input),
        [deepcopy(v) for v in visual.graph.output if v.name.startswith("feat_")] + list(classifier.graph.output),
        list(visual.graph.initializer) + consts + list(classifier.graph.initializer),
    )
    model = helper.make_model(graph, opset_imports=visual.opset_import, ir_version=visual.ir_version)
    onnx.checker.check_model(model)
    onnx.save(model, MODEL)
    config = yaml.safe_load((ROOT / "build/visual/mapper.yaml").read_text())
    config["model_parameters"].update(onnx_model=str(MODEL),
                                      output_model_file_prefix=f"sddf-{SCALE}-visual-head",
                                      node_info=dtype_config)
    config["calibration_parameters"]["calibration_type"] = "default" if PRECISE else "max"
    config["compiler_parameters"].update(jobs=2)
    if EXP_DENSE:
        config["compiler_parameters"]["optimize_level"] = "O2"
    (BUILD / "mapper.yaml").write_text(yaml.safe_dump(config, sort_keys=False))


def test_float(levels):
    visual = session(ROOT / f"onnx/sddf-{SCALE}-visual.onnx")
    combined = session(MODEL)
    train = json.loads((DATA / "deployment-sample.json").read_text())["train"]
    cv2.setNumThreads(1)
    for row in train[:2]:
        image, _ = preprocess(cv2.imread(str(DATA / "images/train" / row["file_name"])))
        feed = {"images": rgb_nchw(image) / np.float32(255)}
        orig = dict(zip((n.name for n in visual.get_outputs()), visual.run(None, feed)))
        new = dict(zip((n.name for n in combined.get_outputs()), combined.run(None, feed)))
        for stride, level in zip(STRIDES, levels):
            feature = f"feat_{stride}"
            expected, expected_gate = level(orig[feature], orig[f"embed_{stride}"], orig[f"global_{stride}"])
            actual = new[f"logits_{stride}"].transpose(0, 2, 3, 1)
            np.testing.assert_array_equal(orig[feature], new[feature])
            np.testing.assert_allclose(expected, actual, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(spatial_gate(actual, new[feature], level), expected_gate, rtol=1e-5, atol=1e-5)
            print(f"Float equivalence {row['id']} {stride}: {np.abs(actual - expected).max():.8f}", flush=True)


if __name__ == "__main__":
    with np.load(ROOT / f"board-assets/sddf-{SCALE}-ovcod-text-bank.npz") as bank:
        levels = [DynamicLevel(bank, stride) for stride in STRIDES]
    export(levels)
    test_float(levels)
