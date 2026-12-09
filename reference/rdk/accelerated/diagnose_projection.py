from pathlib import Path
from time import perf_counter
import cv2
import numpy as np
from run_batch import BoardGraph, output_float
from run_optimized import nhwc
from dynamic_head import normalize
from vision_io import STRIDES, preprocess

visual = BoardGraph(Path("models/sddf-s-visual.bin"))
outputs, _ = visual({"images": preprocess(cv2.imread("downloads/ovcod/images/test/NC4K-22-Crab-1201.jpg"))[0]})
inputs = {f"embed_{s}": normalize(nhwc(outputs[f"embed_{s}"], 512)) for s in STRIDES}
models = [BoardGraph(Path(f"accelerated/sddf-s-projection{tag}.bin")) for tag in ("", "-int-io")]
result = []
for model in models:
    start = perf_counter()
    packed = {k: model.pack(k, v) for k, v in inputs.items()}
    pack_ms = (perf_counter() - start) * 1000
    for k, v in packed.items():
        q = model.iq[k]
        print(k, v.shape, v.dtype, v.min(), v.max(), q.quant_type, list(q.scale)[:4], list(q.zero_point)[:4], flush=True)
    start = perf_counter()
    raw = model.model.run({model.name: packed})[model.name]
    run_ms = (perf_counter() - start) * 1000
    start = perf_counter()
    post = {k: output_float(v, model.oq[k]) for k, v in raw.items()}
    post_ms = (perf_counter() - start) * 1000
    for k, v in raw.items():
        q = model.oq[k]
        print(k, v.shape, v.dtype, v.strides, v.min(), v.max(), q.quant_type, list(q.scale)[:4], list(q.zero_point)[:4], flush=True)
    result.append(post)
    print("times", pack_ms, run_ms, post_ms, flush=True)

for key in result[0]:
    a, b = (nhwc(item[key], 870).reshape(-1) for item in result)
    print(key, "cosine", a @ b / np.sqrt((a @ a) * (b @ b)), "meanabs", np.abs(a - b).mean())
