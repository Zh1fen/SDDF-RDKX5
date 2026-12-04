"""Rewrite SDDF's dynamic cosine classifier for compilation on the X5 BPU."""
import argparse
import json
import os

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import yaml
from onnx import TensorProto, helper, numpy_helper

from dynamic_head import DynamicLevel, normalize
from export_projection import BUILD as PROJECTION, DATA, ROOT, SCALE
from run_optimized import fuse_prototypes
from vision_io import STRIDES, preprocess, rgb_nchw


PRECISE = os.getenv("SDDF_PRECISE") == "1"
CONV_SUM = PRECISE or os.getenv("SDDF_CONV_SUM") == "1"
EXP_DENSE = CONV_SUM or os.getenv("SDDF_EXP_DENSE") == "1"
EXP_MATMUL = os.getenv("SDDF_EXP_MATMUL") == "1"
USE_EXP = EXP_DENSE or EXP_MATMUL
BUILD_SUFFIX = "-convsum-precise" if PRECISE else "-convsum" if CONV_SUM else "-dense" if EXP_DENSE else ""
BUILD_NAME = "classifier" + (BUILD_SUFFIX or ("-exp" if EXP_MATMUL else "-tiled"))
BUILD = ROOT / "accelerated" / BUILD_NAME
MODEL = BUILD / f"sddf-{SCALE}-classifier.onnx"


def session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def export(levels):
    inputs, outputs, constants, nodes, softmax = [], [], [], [], {}
    for stride, level in zip(STRIDES, levels):
        size = 640 // stride
        classes, count, channels = level.w.shape
        flattened = classes * count
        assert level.mask.all(), "The fixed vocabulary must have all prototype slots populated."

        def const(name, value):
            name = f"{name}_{stride}"
            constants.append(numpy_helper.from_array(np.asarray(value), name))
            return name

        def op(name, op_type, *args, **attrs):
            name = f"{name}_{stride}"
            nodes.append(helper.make_node(op_type, args, [name], name=name, **attrs))
            return name

        embed, context = f"embed_{stride}", f"global_sim_{stride}"
        inputs.append(helper.make_tensor_value_info(embed, TensorProto.FLOAT, [1, channels, size, size]))
        inputs.append(helper.make_tensor_value_info(context, TensorProto.FLOAT, [1, flattened, 1, 1]))
        outputs.append(helper.make_tensor_value_info(f"logits_{stride}", TensorProto.FLOAT, [1, classes, size, size]))
        cos = op("similarity", "Conv", embed, const("prototypes", level.flat.reshape(flattened, channels, 1, 1)),
                 kernel_shape=[1, 1])
        weights = op("centered", "Sub", cos, context)
        weights = op("scaled", "Mul", weights, const("temperature", np.float32(level.tau.item())))
        if not CONV_SUM:
            pos_first = const("position_major_shape", np.array([1, size * size // 10, classes * 10, count], np.int64))
            cls_nhwc = const("logits_nhwc_shape", np.array([1, size, size, classes], np.int64))
        if not EXP_DENSE:
            nhwc = const("projection_nhwc_shape", np.array([1, size, size, flattened], np.int64))
        if USE_EXP:
            # The softmax denominator cancels. The bank's smallest Gram
            # eigenvalue bounds the normalized squared norm by lambda_min/K.
            assert np.linalg.eigvalsh(level.gram).min() / count > 1e-12
            folded = op("exp_attention", "Exp", weights)
            if EXP_DENSE:
                gram = np.zeros((flattened, flattened, 1, 1), dtype=np.float32)
                for cls in range(classes):
                    block = slice(cls * count, (cls + 1) * count)
                    gram[block, block, 0, 0] = level.gram[cls].T
                mixed = op("gram_projection", "Conv", folded, const("gram", gram), kernel_shape=[1, 1])
            else:
                rows = op("attention_to_nhwc", "Transpose", folded, perm=[0, 2, 3, 1])
                rows = op("attention_rows", "Reshape", rows,
                          const("rows_shape", np.array([1, size * size, classes, count], np.int64)))
                rows = op("attention_per_class", "Transpose", rows, perm=[0, 2, 1, 3])
                mixed = op("gram_matmul", "MatMul", rows, const("gram", level.gram[None]))
                mixed = op("mixed_per_location", "Transpose", mixed, perm=[0, 2, 1, 3])
                mixed = op("mixed_nhwc", "Reshape", mixed, nhwc)
                mixed = op("gram_projection", "Transpose", mixed, perm=[0, 3, 1, 2])
        else:
            weights = op("scaled_to_nhwc", "Transpose", weights, perm=[0, 2, 3, 1])
            weights = op("category_blocks", "Reshape", weights, pos_first)
            attn = op("prototype_softmax", "Softmax", weights, axis=3)
            softmax[attn] = {"ON": "BPU"}
            folded = op("attention_nhwc", "Reshape", attn, nhwc)
            folded = op("attention", "Transpose", folded, perm=[0, 3, 1, 2])
            # Each convolution group multiplies one class by its prototype Gram matrix.
            gram = level.gram.transpose(0, 2, 1).reshape(flattened, count, 1, 1).copy()
            mixed = op("gram_projection", "Conv", folded, const("gram", gram), kernel_shape=[1, 1], group=classes)
        norm = op("weighted_gram", "Mul", folded, mixed)
        numerator = op("weighted_cos", "Mul", folded, cos)

        if CONV_SUM:
            # A channel-only sum can stay in the accelerator's native layout.
            # The only nonzero weights connect a class to its own prototypes.
            reducer = np.repeat(np.eye(classes, dtype=np.float32), count, axis=1)
            reduce_weight = const("prototype_sum", reducer[:, :, None, None])

        def sum_prototypes(prefix, value):
            if CONV_SUM:
                return op(prefix + "_sum", "Conv", value, reduce_weight, kernel_shape=[1, 1])
            value = op(prefix + "_nhwc", "Transpose", value, perm=[0, 2, 3, 1])
            value = op(prefix + "_prototype_rows", "Reshape", value, pos_first)
            return op(prefix + "_sum", "ReduceSum", value, axes=[3], keepdims=1)

        square_length = sum_prototypes("norm", norm)
        if not USE_EXP:
            eps = const("epsilon", np.float32(1e-12))
            square_length = op("safe_norm", "Clip", square_length, eps)
        if PRECISE:
            # In the cosine domain |sim-context| <= 2. The eigenspectrum of
            # this bank bounds the unnormalized squared norm away from zero.
            lower = np.linalg.eigvalsh(level.gram).min() * count * np.exp(-4.0 * level.tau.item())
            eps = const("exp_norm_floor", np.float32(lower * 0.5))
            square_length = op("norm_floor", "Clip", square_length, eps)
        length = op("prototype_length", "Sqrt", square_length)
        weighted_cosine = sum_prototypes("numerator", numerator)
        if PRECISE:
            inverse = op("norm_inverse", "Reciprocal", length)
            cosine = op("fused_cosine", "Mul", weighted_cosine, inverse)
        else:
            cosine = op("fused_cosine", "Div", weighted_cosine, length)
        scaled = op("classification_scaled", "Mul", cosine, const("scale", np.float32(level.scale.item())))
        bias = const("bias", np.float32(level.bias.item()))
        if CONV_SUM:
            op("logits", "Add", scaled, bias)
        else:
            shifted = op("classification_biased", "Add", scaled, bias)
            logits = op("classification_nhwc", "Reshape", shifted, cls_nhwc)
            op("logits", "Transpose", logits, perm=[0, 3, 1, 2])

    graph = helper.make_graph(nodes, f"sddf_{SCALE}_classifier", inputs, outputs, constants)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)], ir_version=7)
    onnx.checker.check_model(model)
    onnx.save(model, MODEL)

    config = yaml.safe_load((PROJECTION / "mapper.yaml").read_text())
    config["model_parameters"].update(onnx_model=str(MODEL),
                                      output_model_file_prefix=f"sddf-{SCALE}-classifier", node_info=softmax)
    keys = [n.name for n in inputs]
    config["input_parameters"] = {
        k: ";".join(v.split(";")[:1] * len(keys)) for k, v in config["input_parameters"].items()
    }
    config["input_parameters"]["input_name"] = ";".join(keys)
    config["calibration_parameters"].update(
        cal_data_type=";".join(["float32"] * len(keys)),
        cal_data_dir=";".join(str((PROJECTION if key.startswith("embed_") else BUILD) / "cal" / key) for key in keys),
        calibration_type="max",
    )
    if USE_EXP:
        config["compiler_parameters"]["optimize_level"] = "O2"
    (BUILD / "mapper.yaml").write_text(yaml.safe_dump(config, sort_keys=False))


def calibrate(levels):
    vis = session(ROOT / f"onnx/sddf-{SCALE}-visual.onnx")
    keys = [f"global_{stride}" for stride in STRIDES]
    cv2.setNumThreads(1)
    train = json.loads((DATA / "deployment-sample.json").read_text())["train"]
    for index, row in enumerate(train, 1):
        image, _ = preprocess(cv2.imread(str(DATA / "images/train" / row["file_name"])))
        glob = vis.run(keys, {"images": rgb_nchw(image) / np.float32(255)})
        for stride, level, value in zip(STRIDES, levels, glob):
            folder = BUILD / "cal" / f"global_sim_{stride}"
            folder.mkdir(exist_ok=True, parents=True)
            context = normalize(normalize(value.reshape(1, -1))) @ level.flat.T
            context.tofile(folder / f"{index:03}.float32")


def check(levels):
    model = session(MODEL)
    for index in (1, 13):
        feed = {}
        for stride, level in zip(STRIDES, levels):
            size = 640 // stride
            name, context = f"embed_{stride}", f"global_sim_{stride}"
            feed[name] = np.fromfile(PROJECTION / "cal" / name / f"{index:03}.float32", np.float32).reshape(1, 512, size, size)
            feed[context] = np.fromfile(BUILD / "cal" / context / f"{index:03}.float32", np.float32).reshape(1, len(level.flat), 1, 1)
        outputs = model.run(None, feed)
        for stride, level, output in zip(STRIDES, levels, outputs):
            cosine = feed[f"embed_{stride}"].transpose(0, 2, 3, 1) @ level.flat.T
            expected = fuse_prototypes(cosine, feed[f"global_sim_{stride}"], level)
            actual = output.transpose(0, 2, 3, 1).reshape(expected.shape)
            print(f"Float equivalence image {index} stride {stride}: {np.abs(actual - expected).max():.8f}", flush=True)
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    with np.load(ROOT / f"board-assets/sddf-{SCALE}-ovcod-text-bank.npz") as bank:
        levels = [DynamicLevel(bank, stride) for stride in STRIDES]
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reuse-calibration", action="store_true")
    mode.add_argument("--export-only", action="store_true")
    args = parser.parse_args()
    BUILD.mkdir(parents=True, exist_ok=True)
    export(levels)
    if not args.export_only:
        if not args.reuse_calibration:
            calibrate(levels)
        check(levels)
