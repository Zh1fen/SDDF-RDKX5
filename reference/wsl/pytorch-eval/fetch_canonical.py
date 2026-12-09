
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import os
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote, urljoin

base = "https://download.pytorch.org/whl/cu121/"
downloads = [
    ("torchvision", "torchvision-0.16.2+cu121-cp310-cp310-linux_x86_64.whl", 6844878),
    ("torch", "torch-2.1.2+cu121-cp310-cp310-linux_x86_64.whl", 2200673027),
]
def curl(*args):
    return subprocess.run(["curl", "-fLsS", "--max-time", "26", *args], capture_output=True)
def download_range(url, path, start, stop):
    for attempt in range(8):
        route = ["--noproxy", "*"] if attempt % 3 != 2 else []
        target = url if attempt == 0 else f"{url}?sddf_part={start}&attempt={attempt}"
        result = curl(*route, "-r", f"{start}-{stop-1}", "-w", "\n%header{content-range}", target)
        data, sep, header = result.stdout.rpartition(b"\n")
        if result.returncode == 0 and header.startswith(f"bytes {start}-{stop-1}/".encode()) and len(data) == stop-start:
            with path.open("r+b", buffering=0) as stream:
                os.pwrite(stream.fileno(), data, start)
            return stop-start
    raise OSError(f"Range {start}:{stop}: {result.stderr.decode()}")
def valid(fd, start, stop):
    try:
        return os.lseek(fd, start, os.SEEK_DATA) == start and os.lseek(fd, start, os.SEEK_HOLE) >= stop
    except OSError:
        return False
def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
out = Path("wheels")
out.mkdir(exist_ok=True)
for project, name, size in downloads:
    page = base + project + "/"
    html = curl("--retry", "2", page)
    html.check_returncode()
    (href,) = [match for match in re.findall(r'href="([^"]+)"', html.stdout.decode())
               if unquote(match.partition("#")[0]).endswith("/" + name)]
    url, _, digest = urljoin(page, href).partition("#sha256=")
    url = url.replace("://download-r2.pytorch.org/", "://download.pytorch.org/")
    assert len(digest) == 64
    path = out / name
    if path.exists() and sha256(path) == digest:
        print(f"Verified {name}", flush=True)
        continue
    part = path.with_suffix(".part")
    with part.open("a+b") as stream:
        stream.truncate(size)
    chunk = 2 * 1024 * 1024
    with part.open("rb") as stream:
        needed = [(start, min(start+chunk, size)) for start in range(0, size, chunk)
                  if not valid(stream.fileno(), start, min(start+chunk, size))]
    seen = 0
    with ThreadPoolExecutor(max_workers=32) as pool:
        for index, job in enumerate(as_completed(pool.submit(download_range, url, part, *p) for p in needed), 1):
            seen += job.result()
            if index == len(needed) or index % 16 == 0:
                print(f"{project}: {seen/1e6:.0f} MB received, {index}/{len(needed)} segments", flush=True)
    assert sha256(part) == digest, name
    part.replace(path)
    print(f"Verified {name}", flush=True)

