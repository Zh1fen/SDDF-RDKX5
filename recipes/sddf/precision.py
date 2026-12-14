"""Derive precision variants from the same rewritten graph and calibration recipe."""
import argparse
from pathlib import Path

import yaml


def configure(scale, precision):
    template = Path(__file__).with_name(f"mapper-{scale}.yaml")
    config = yaml.safe_load(template.read_text(encoding="utf-8"))
    model = config["model_parameters"]
    if precision == "int8":
        model.pop("node_info", None)
    elif precision == "int16":
        config["calibration_parameters"]["optimization"] = "set_Conv_input_int16;set_Conv_output_int16"
    elif precision != "mixed":
        raise ValueError(precision)
    if precision != "mixed":
        model["output_model_file_prefix"] = f"sddf-{scale}-{precision}"
    return config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scale", choices=list("sml"))
    parser.add_argument("precision", choices=("mixed", "int8", "int16"))
    args = parser.parse_args()
    print(yaml.safe_dump(configure(args.scale, args.precision), sort_keys=False), end="")
