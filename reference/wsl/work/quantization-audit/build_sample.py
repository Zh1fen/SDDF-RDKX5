from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import random

root = Path(__file__).resolve().parent
annotations = Path("downloads/ovcod/annotations/test.json")
dataset = json.loads(annotations.read_text())
images = dataset["images"]
annotation_sha = hashlib.sha256(annotations.read_bytes()).hexdigest()
seen_in = defaultdict(set)
for annotation in dataset["annotations"]:
    seen_in[annotation["category_id"]].add(annotation["image_id"])

rng = random.Random(51028)
selected = set(rng.sample([row["id"] for row in images], 768))
for category, image_ids in sorted(seen_in.items()):
    add = min(len(image_ids), 3) - len(image_ids.intersection(selected))
    if add > 0:
        selected.update(rng.sample(sorted(image_ids - selected), add))
sample = {"test": [row for row in images if row["id"] in selected]}
(root / "test-sample.json").write_text(json.dumps(sample, separators=(",", ":")) + "\n")
print(f"Selected {len(selected)} of {len(images)} images with coverage of {len(seen_in)} categories")

predicted_filenames = {
    "float-precise": "float/float-precise.jsonl.gz",
    **{f"bpu-{profile}": f"board/results/predictions/bpu-{profile}.jsonl.gz"
       for profile in ("mixed", "int8", "int16")},
}
for scale in ("m", "l"):
    run = Path(f"sddf-{scale}-quant")
    report = json.loads((run / "comparison.json").read_text())
    assert report["accuracy"]["annotations_sha256"] == annotation_sha
    assert report["accuracy"]["images"] == len(images)
    for profile, relative in predicted_filenames.items():
        source = run / relative
        out = root / f"predictions_{scale}" / source.name
        with source.open("rb") as data:
            assert hashlib.file_digest(data, "sha256").hexdigest() == report["accuracy"]["models"][profile]["predictions_sha256"]
        included, found = set(), set()
        with gzip.open(source, "rt") as stream, gzip.open(out, "wt", compresslevel=1) as subset:
            for line in stream:
                image_id = json.loads(line)["id"]
                assert image_id not in found
                found.add(image_id)
                if image_id in selected:
                    subset.write(line)
                    included.add(image_id)
        assert included == selected and found == {row["id"] for row in images}
        if profile.startswith("bpu-"):
            with (run / "board" / "models" / f"{profile}.bin").open("rb") as model:
                assert hashlib.file_digest(model, "sha256").hexdigest() == report["profiles"][profile[4:]]["bin_sha256"]
print("Verified full image coverage and SHA-256 for all eight original prediction streams and six BINs")
