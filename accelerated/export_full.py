"""Connect the BPU classifier, SF-GLU gate and box regression in one graph."""
import json

import cv2
import numpy as np
import onnx
import yaml
from onnx import TensorProto, helper, numpy_helper

from dynamic_head import DynamicLevel
from export_visual_head import BUILD as VISUAL_HEAD, MODEL as HEAD_MODEL, BUILD_SUFFIX, DATA, EXP_DENSE, PRECISE, ROOT, session
from vision_io import STRIDES, preprocess, rgb_nchw
from export_sddf import SCALE


BUILD = ROOT / "accelerated" / ("full" + BUILD_SUFFIX)
MODEL = BUILD / f"sddf-{SCALE}-full.onnx"


def export(levels):
    head = onnx.load(HEAD_MODEL)
    reg = onnx.load(ROOT / f"onnx/sddf-{SCALE}-regression.onnx")
    for node in reg.graph.node:
        node.name = "regression_" + node.name
    ops, consts, dtype_config = [], [], {}
    for stride, level in zip(STRIDES, levels):
        size = 640 // stride

        def op(name, kind, *inputs, **attrs):
            name = f"sf_{name}_{stride}"
            ops.append(helper.make_node(kind, inputs, [name], name=name, **attrs))
            return name

        def constant(name, value):
            name = f"sf_{name}_{stride}"
            consts.append(numpy_helper.from_array(np.asarray(value, order="C"), name))
            return name

        logits = f"logits_{stride}"
        class_peak = op("class_peak", "ReduceMax", logits, axes=[1], keepdims=1)
        saliency = op("saliency", "Sigmoid", class_peak)
        if EXP_DENSE:
            def peak_index(name, value, axis, transpose):
                maximum = op(name + "_max", "ReduceMax", value, axes=[axis], keepdims=1)
                along_channels = op(name + "_nchw", "Transpose", maximum, perm=transpose)
                peak = op(name + "_anchor", "ArgMax", along_channels, axis=1, keepdims=1)
                return op(name, "Cast", peak, to=TensorProto.FLOAT)

            row = peak_index("row", class_peak if PRECISE else saliency, 3, [0, 2, 1, 3])
            grid_row = constant("row_ids", np.arange(size, dtype=np.float32).reshape(1, 1, size, 1))
            row_distance = op("row_distance", "Abs", op("row_delta", "Sub", grid_row, row))
            one = constant("unit", np.float32(1.0))
            zero = constant("zero", np.float32(0.0))
            mask = op("keep_row", "Sub", one, op("other_rows", "Clip", row_distance, zero, one))
            if PRECISE:
                suppress = op("suppress_other_rows", "Mul", op("outside_row", "Sub", one, mask),
                              constant("row_penalty", np.float32(4.0 * level.scale.item())))
                selected = op("selected_row", "Sub", class_peak, suppress)
                for name in (class_peak, selected):
                    dtype_config[name] = {"OutputType": "int16"}
            else:
                selected = op("selected_row", "Mul", saliency, mask)
            col = peak_index("col", selected, 2, [0, 3, 2, 1])
        else:
            flattened = op("locations", "Reshape", saliency,
                           constant("argmax_shape", np.array([1, size * size, 1, 1], np.int64)))
            peak = op("anchor_index", "ArgMax", flattened, axis=1, keepdims=1)
            index = op("index_float", "Cast", peak, to=TensorProto.FLOAT)
            width = constant("width", np.float32(size))
            half = constant("half", np.float32(0.5))
            row = op("row", "Floor", op("row_fraction", "Div", op("index_center", "Add", index, half), width))
            col = op("col", "Sub", index, op("row_offset", "Mul", row, width))
        dy = op("delta_y", "Sub", constant("grid_y", np.arange(size, dtype=np.float32).reshape(1, 1, size, 1)), row)
        dx = op("delta_x", "Sub", constant("grid_x", np.arange(size, dtype=np.float32).reshape(1, 1, 1, size)), col)
        dist = op("distance", "Sqrt", op("distance_sq", "Add", op("dy_sq", "Mul", dy, dy), op("dx_sq", "Mul", dx, dx)))
        decay = op("decay", "Sigmoid", op("tempered_dist", "Mul", dist, constant("d_temp", np.float32(level.d_temp.item()))))
        saliency = op("saliency_nhwc", "Transpose", saliency, perm=[0, 2, 3, 1])
        decay = op("decay_nhwc", "Transpose", decay, perm=[0, 2, 3, 1])
        gate_w = constant("gate_w", level.gate_w.reshape(1, 1, 1, -1))
        gate_b = constant("gate_b", level.gate_b.reshape(1, 1, 1, -1))
        gate = op("biased", "Add", op("weighted", "Mul", saliency, gate_w), gate_b)
        scaled = op("gate", "Sigmoid", op("spatially_weighted", "Div", gate, decay))
        multiplier = op("residual_multiplier", "Add", scaled, constant("one", np.float32(1.0)))
        feature = op("gated_feature", "Mul", f"feat_{stride}", multiplier)
        feature = op("gated_nchw", "Transpose", feature, perm=[0, 3, 1, 2])

        for name in (saliency, decay, scaled):
            dtype_config[name] = {"OutputType": "int16"}

        for node in reg.graph.node:
            for i, name in enumerate(node.input):
                if name == f"gate_{stride}":
                    node.input[i] = feature

    graph = helper.make_graph(
        list(head.graph.node) + ops + list(reg.graph.node),
        f"sddf_{SCALE}_full",
        list(head.graph.input),
        [value for value in head.graph.output if value.name.startswith("logits_")] + list(reg.graph.output),
        list(head.graph.initializer) + consts + list(reg.graph.initializer),
    )
    model = helper.make_model(graph, opset_imports=head.opset_import, ir_version=head.ir_version)
    onnx.checker.check_model(model)
    onnx.save(model, MODEL)
    config = yaml.safe_load((VISUAL_HEAD / "mapper.yaml").read_text())
    config["model_parameters"].update(onnx_model=str(MODEL), output_model_file_prefix=f"sddf-{SCALE}-full")
    config["model_parameters"]["node_info"].update(dtype_config)
    (BUILD / "mapper.yaml").write_text(yaml.safe_dump(config, sort_keys=False))


def test_float(levels):
    visual = session(ROOT / f"onnx/sddf-{SCALE}-visual.onnx")
    regression = session(ROOT / f"onnx/sddf-{SCALE}-regression.onnx")
    combined = session(MODEL)
    train = json.loads((DATA / "deployment-sample.json").read_text())["train"]
    cv2.setNumThreads(1)
    for row in train[:2]:
        image, _ = preprocess(cv2.imread(str(DATA / "images/train" / row["file_name"])))
        feed = {"images": rgb_nchw(image) / np.float32(255)}
        source = dict(zip((n.name for n in visual.get_outputs()), visual.run(None, feed)))
        actual = dict(zip((n.name for n in combined.get_outputs()), combined.run(None, feed)))
        gates = {}
        for stride, level in zip(STRIDES, levels):
            logits, gate = level(source[f"feat_{stride}"], source[f"embed_{stride}"], source[f"global_{stride}"])
            gates[f"gate_{stride}"] = np.ascontiguousarray(gate.transpose(0, 3, 1, 2))
            np.testing.assert_allclose(actual[f"logits_{stride}"].transpose(0, 2, 3, 1),
                                       logits, atol=1e-5, rtol=1e-5)
        expected = dict(zip((n.name for n in regression.get_outputs()), regression.run(None, gates)))
        for name, value in expected.items():
            error = np.abs(actual[name] - value).max()
            print(f"Float equivalence {row['id']} {name}: {error:.8f}", flush=True)
            np.testing.assert_allclose(actual[name], value, atol=2e-5, rtol=1e-5)


if __name__ == "__main__":
    with np.load(ROOT / f"board-assets/sddf-{SCALE}-ovcod-text-bank.npz") as bank:
        levels = [DynamicLevel(bank, stride) for stride in STRIDES]
    export(levels)
    test_float(levels)
