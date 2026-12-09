import json
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import numpy as np

from vision_io import nv12, preprocess


ROOT = Path(__file__).resolve().parents[1] / "downloads/ovcod"


def nv12_interleaved(image):
    h, w = image.shape[:2]
    ycc = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    half = cv2.resize(ycc, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    out = np.empty((h * 3 // 2, w), dtype=np.uint8)
    cv2.mixChannels([ycc], [out[:h]], (0, 0))
    cv2.mixChannels([half], [out[h:].reshape(h // 2, w // 2, 2)], (2, 0, 1, 1))
    return out.ravel()


manifest = json.loads((ROOT / "deployment-sample.json").read_text())["test"]
timings = {threads: [] for threads in (1, 2, 4, 8)}
pack = {"existing": [], "interleaved": []}
divergences = 0
for index, row in enumerate(manifest):
    cv2.setNumThreads(1)
    original = cv2.imread(str(ROOT / "images/test" / row["file_name"]))
    reference, transform = preprocess(original)
    reference_nv12 = nv12(reference)
    order = [1, 2, 4, 8]
    order = order[index % 4:] + order[:index % 4]
    for threads in order:
        cv2.setNumThreads(threads)
        start = perf_counter()
        image, restored = preprocess(original)
        timings[threads].append((perf_counter() - start) * 1000)
        assert restored == transform and np.array_equal(image, reference), (row["file_name"], threads)
    cv2.setNumThreads(1)
    funcs = [("existing", nv12), ("interleaved", nv12_interleaved)]
    if index % 2:
        funcs.reverse()
    for name, func in funcs:
        start = perf_counter()
        data = func(reference)
        pack[name].append((perf_counter() - start) * 1000)
        if not np.array_equal(data, reference_nv12):
            divergences += 1

print("Byte-identical resized images; p50 ms by OpenCV thread count",
      {t: round(median(times), 3) for t, times in timings.items()})
print("NV12 p50 ms", {c: round(median(times), 3) for c, times in pack.items()},
      "images with differences", divergences)
