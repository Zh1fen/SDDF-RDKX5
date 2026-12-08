"""Read selected OVCOD-D image files from the official ModelScope ZIP."""
import argparse
import concurrent.futures
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import random
import re
import struct
import tempfile
import time
import urllib.request
import zipfile
import zlib

ROOT = Path("downloads/ovcod")
URL = "https://www.modelscope.cn/datasets/yifengzhan/OVCOD-D/resolve/master/images"
SIZE = 2290442893


def http_range(start, length):
    end = start + length - 1
    request = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end}"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                expected = f"bytes {start}-{end}/{SIZE}"
                if response.status != 206 or response.headers["Content-Range"] != expected:
                    raise OSError("Unexpected ModelScope range response")
                payload = response.read(length + 1)
                if len(payload) != length:
                    raise OSError("Incomplete ModelScope range response")
                return payload
        except (OSError, TimeoutError):
            if attempt == 3:
                raise
            time.sleep(attempt + 1)


class RemoteArchive(io.RawIOBase):
    def __init__(self):
        self.position = 0

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0, self.position, SIZE)[whence] + offset
        if self.position < 0:
            raise OSError("Negative seek")
        return self.position

    def read(self, size=-1):
        size = SIZE - self.position if size < 0 else min(size, SIZE - self.position)
        if size <= 0:
            return b""
        data = http_range(self.position, size)
        self.position += size
        return data


def choose():
    rng = random.Random(20261129)
    dataset = {}
    for split in ("train", "test"):
        source = json.loads((ROOT / "annotations" / f"{split}.json").read_text())
        annotations = {}
        for a in source["annotations"]:
            if not a["iscrowd"]:
                annotations.setdefault(a["image_id"], []).append({k: a[k] for k in ("category_id", "bbox", "area")})
        images = sorted(source["images"], key=lambda im: im["id"])
        rng.shuffle(images)
        chosen = []
        groups = [(range(40), 48)] if split == "train" else [(range(40), 12), (range(40, 87), 12)]
        for ids, limit in groups:
            covered = set()
            candidates = [im for im in images if annotations.get(im["id"]) and
                          all(a["category_id"] in ids for a in annotations[im["id"]])]
            unique = []
            for im in candidates:
                new_classes = {a["category_id"] for a in annotations[im["id"]]} - covered
                if new_classes:
                    unique.append(im)
                    covered.update(new_classes)
            selected = (unique + [im for im in candidates if im not in unique])[:limit]
            assert len(selected) == limit
            chosen.extend({**im, "objects": annotations[im["id"]]} for im in selected)
        dataset[split] = chosen
        dataset["categories"] = source["categories"]
    return dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Use a local copy of the official images ZIP")
    args = parser.parse_args()

    dataset = choose()
    checksums = {}
    for line in Path("recipes/sample-images.sha256").read_text().splitlines():
        digest, path = line.split("  ", 1)
        checksums[Path(path)] = digest

    def publish(path, payload):
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            try:
                file.write(payload)
                file.close()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)

    def verified(payload, target):
        return hashlib.sha256(payload).hexdigest() == checksums[target]

    files = [
        (PurePosixPath("images", split, row["file_name"]), ROOT / "images" / split / row["file_name"])
        for split in ("train", "test") for row in dataset[split]
    ]
    if {path for _, path in files} != checksums.keys():
        raise ValueError("OVCOD-D annotations do not match the released calibration and smoke-test sample.")
    missing = [(rel, path) for rel, path in files if not path.is_file() or not verified(path.read_bytes(), path)]

    def save(payload, path):
        if not verified(payload, path):
            raise ValueError(f"Release checksum mismatch for {path}")
        publish(path, payload)

    if missing and args.archive is not None:
        with zipfile.ZipFile(args.archive) as archive:
            for rel, target in missing:
                save(archive.read(str(rel)), target)
    elif missing:
        try:
            with zipfile.ZipFile(RemoteArchive()) as archive:
                entries = {str(PurePosixPath(entry.filename)): entry for entry in archive.infolist()}

            def extract(item):
                rel, target = item
                entry = entries[str(rel)]
                header = http_range(entry.header_offset, 30)
                if header[:4] != b"PK\x03\x04":
                    raise ValueError(f"Invalid ZIP local header for {rel}")
                filename_length, extra_length = struct.unpack_from("<HH", header, 26)
                payload = http_range(entry.header_offset + 30 + filename_length + extra_length, entry.compress_size)
                if entry.compress_type == zipfile.ZIP_DEFLATED:
                    payload = zlib.decompress(payload, -15)
                elif entry.compress_type != zipfile.ZIP_STORED:
                    raise ValueError(f"Unsupported ZIP method for {rel}")
                if len(payload) != entry.file_size or zlib.crc32(payload) != entry.CRC:
                    raise ValueError(f"ZIP integrity check failed for {rel}")
                save(payload, target)

            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                for count, _ in enumerate(pool.map(extract, missing), start=1):
                    if count % 12 == 0 or count == len(missing):
                        print(f"Downloaded and verified {count}/{len(missing)} sample images", flush=True)
        except OSError as error:
            parser.exit(1, f"Could not read the ModelScope ZIP by ranges: {error}. "
                        "Download the official images ZIP and set SDDF_IMAGES_ZIP. See docs/build.md.\n")

    manifest = ROOT / "deployment-sample.json"
    publish(manifest, (json.dumps(dataset, indent=2) + "\n").encode())
    print(f"Verified {len(files)} sample images (48 train, 24 test).")


if __name__ == "__main__":
    main()
