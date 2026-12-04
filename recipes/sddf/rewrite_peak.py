"""Replace row/column ArgMax + Cast with first-maximum selection on Bayes-E."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper
import yaml


ROOT = Path(__file__).resolve().parents[2]
RECIPES = Path(__file__).resolve().parent
STRIDES = (8, 16, 32)


def rewrite_peak(graph, strides, node_info, margin, soft):
    replacements = {}
    removed = set()
    node_by_name = {node.name: node for node in graph.node}
    for stride in strides:
        size = 640 // stride
        for axis in ("row", "col"):
            name = f"sf_{axis}_{stride}"
            anchor = node_by_name[f"sf_{axis}_anchor_{stride}"]
            cast = node_by_name[name]
            assert anchor.op_type == "ArgMax" and cast.op_type == "Cast"
            assert list(cast.input) == list(anchor.output)
            assert {a.name: helper.get_attribute_value(a) for a in anchor.attribute} == {
                "axis": 1, "keepdims": 1,
            }
            value = anchor.input[0]

            def append(suffix, kind, *inputs, **attrs):
                output = name + suffix
                nodes.append(helper.make_node(kind, inputs, [output], name=output, **attrs))
                node_info[output] = {"OutputType": "int16"}
                return output

            def constant(suffix, value):
                field = name + suffix
                data = np.array(value, dtype=np.float32)
                graph.initializer.append(numpy_helper.from_array(data, field))
                return field

            nodes = []
            maximum = append("_max_value", "ReduceMax", value, axes=[1], keepdims=1)
            gap = append("_gap", "Sub", maximum, value)
            if soft:
                # A flat interval around zero prevents rounding noise from
                # clearing the true peak in the quantized graph.
                low = constant("_low", margin)
                high = constant("_high", margin * 2)
                bounded = append("_bounded", "Clip", gap, low, high)
                peak_weight = append("_peak_weight", "Sub", high, bounded)
                mask = append("_is_peak", "Mul", peak_weight, constant("_gain", 1 / margin))
            else:
                # Shift the rounding boundary away from the true peak on
                # quantized models. The output is still a binary mask.
                if margin:
                    gap = append("_shifted", "Sub", gap, constant("_margin", margin))
                low = constant("_low", -margin)
                high = constant("_high", 1.0 - margin)
                bounded = append("_bounded", "Clip", gap, low, high)
                nonpeak = append("_nonpeak", "Ceil", bounded)
                one = constant("_one", 1.0)
                mask = append("_is_peak", "Sub", one, nonpeak)
            # Higher ranks point to smaller indexes, including for exact ties.
            ranks = constant("_ranks", np.arange(size, 0, -1).reshape(1, size, 1, 1))
            ranked = append("_ranked", "Mul", mask, ranks)
            first = append("_first", "ReduceMax", ranked, axes=[1], keepdims=1)
            index = append("", "Sub", constant("_size", size), first)
            assert list(cast.output) == [index]
            replacements[cast.name] = nodes
            removed.add(anchor.name)

    nodes = [
        replacement
        for node in graph.node
        if node.name not in removed
        for replacement in replacements.get(node.name, [node])
    ]
    del graph.node[:]
    graph.node.extend(nodes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=("s", "m", "l"), default="s")
    args = parser.parse_args()
    baseline = ROOT / f"accelerated/full-convsum-precise/sddf-{args.scale}-full.onnx"
    output = ROOT / f"build/sddf-{args.scale}"
    output.mkdir(parents=True, exist_ok=True)
    model = onnx.load(baseline)
    recipe = RECIPES / f"mapper-{args.scale}.yaml"
    config = yaml.safe_load(recipe.read_text())
    node_info = config["model_parameters"]["node_info"]
    expected = dict(node_info)
    rewrite_peak(model.graph, STRIDES, node_info, margin=1 / 512, soft=False)
    if node_info != expected:
        raise ValueError("Rewritten node names or precision differ from the compiler recipe")
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, output / f"sddf-{args.scale}-sf-glu-bpu.onnx")


if __name__ == "__main__":
    main()
