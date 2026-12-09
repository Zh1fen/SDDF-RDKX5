"""Run the original evaluator with an alternate BIN or an NV12 round trip."""
import argparse
from pathlib import Path
import runpy
import sys

import cv2
import numpy as np

from vision_io import nv12

parser = argparse.ArgumentParser()
parser.add_argument("scale", choices=("m", "l"))
parser.add_argument("--bin", type=Path)
parser.add_argument("--name", default="bpu-int16-percentile")
parser.add_argument("--nv12", action="store_true")
args, remaining = parser.parse_known_args()
if bool(args.bin) == args.nv12:
    parser.error("Select one of --bin and --nv12")
module = runpy.run_path(f"sddf-{args.scale}-quant/board/predict.py")
main = module["main"]
if args.bin:
    if not args.name.startswith("bpu-"):
        parser.error("The BIN result name must start with bpu-")
    name = args.name
    main.__globals__["MODELS"][name] = args.bin
else:
    import run_batch

    rgb_nchw = run_batch.rgb_nchw

    def roundtrip(image):
        height, width = image.shape[:2]
        packed = nv12(image)
        y = packed[:height * width].reshape(height, width)
        uv = packed[height * width:].reshape(height // 2, width)
        cb = cv2.resize(uv[:, 0::2], (width, height), interpolation=cv2.INTER_NEAREST)
        cr = cv2.resize(uv[:, 1::2], (width, height), interpolation=cv2.INTER_NEAREST)
        rgb = cv2.cvtColor(cv2.merge((y, cr, cb)), cv2.COLOR_YCrCb2BGR)
        return rgb_nchw(rgb)

    run_batch.rgb_nchw = roundtrip
    name = "float-precise"

sys.argv = [sys.argv[0], name, *remaining]
main()
