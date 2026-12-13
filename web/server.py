"""LAN image detection and comparison on RDK X5."""
import argparse
import base64
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from ipaddress import ip_address, ip_network
import json
import logging
from pathlib import Path
import sys
from threading import BoundedSemaphore
from time import perf_counter
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent
sys.path[:0] = [str(ROOT / "deploy"), str(ROOT / "accelerated")]
from baselines import BASELINES, BaselineDetector
from camera import Camera, CameraError
from classic_yolo import CLASSIC_MODELS, COCO_LABELS, ClassicDetector
from prompt_encoder import PromptEncoder, available as prompt_encoder_available, parse_prompts
from run_batch import BoardGraph
from run_sparse import infer
from vision_io import decode_sparse, preprocess


@dataclass(frozen=True)
class Model:
    name: str
    precision: str
    vocabulary: str
    path: Path


MODELS = {
    "s": Model("SDDF-S", "mixed", "OVCOD-D · 87 类",
               ROOT / "models/sddf-s-sf-glu-bpu.bin"),
    "m": Model("SDDF-M", "mixed", "OVCOD-D · 87 类",
               ROOT / "models/sddf-m-sf-glu-bpu.bin"),
    "l": Model("SDDF-L", "mixed", "OVCOD-D · 87 类",
               ROOT / "models/sddf-l-sf-glu-bpu.bin"),
    **{
        f"{scale}-{profile}": Model(f"SDDF-{scale.upper()} {profile.upper()}", profile,
                                   "OVCOD-D · 87 类", ROOT / f"models/sddf-{scale}-{profile}.bin")
        for profile in ("int8", "int16")
        for scale in ("s", "m", "l")
    },
    "yolo-world": Model("YOLO-World", "official", "OVCOD-D · 87 类 · 3 次运行",
                        BASELINES["yolo-world"].model),
    **{
        model_id: Model(f"DOSOD-{scale.upper()}", "int8", "OVCOD-D · 87 类",
                        BASELINES[model_id].model)
        for scale in ("s", "m", "l")
        for model_id in (f"dosod-{scale}",)
    },
    **{
        model_id: Model(name, "official", "COCO · 80 类", path)
        for model_id, (name, path) in CLASSIC_MODELS.items()
    },
}
DEFAULT_CONFIDENCE = 0.01
MODEL_CACHE_SIZE = 2
MAX_BYTES = 12 * 1024 * 1024
MAX_PIXELS = 20_000_000
FORMATS = {"image/jpeg": "JPEG", "image/png": "PNG", "image/webp": "WEBP"}
CLIPS = ("nightjar-nest", "curlew", "grasshopper", "nightjar-roost")
STATIC = {
    **{f"/clips/{name}.jpg": (f"clips/{name}.jpg", "image/jpeg") for name in CLIPS},
    "/": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/sample.jpg": ("sample.jpg", "image/jpeg"),
    "/samples/butterfly.jpg": ("samples/butterfly.jpg", "image/jpeg"),
    "/samples/cat.jpg": ("samples/cat.jpg", "image/jpeg"),
    "/samples/lizard.jpg": ("samples/lizard.jpg", "image/jpeg"),
    "/samples/seahorse.jpg": ("samples/seahorse.jpg", "image/jpeg"),
}


class RequestError(ValueError):
    def __init__(self, status, message):
        self.status = status
        super().__init__(message)


def load_image(data, content_type):
    try:
        with Image.open(BytesIO(data), formats=list(FORMATS.values())) as image:
            if image.format != FORMATS[content_type]:
                raise RequestError(415, "图片编码与 Content-Type 不一致。")
            if image.width * image.height > MAX_PIXELS:
                raise RequestError(413, "图片像素数超过 2,000 万。")
            if getattr(image, "is_animated", False):
                raise RequestError(415, "请上传单帧图片。")
            image = ImageOps.exif_transpose(image)
            return cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise RequestError(413, "图片像素数超过 2,000 万。") from error
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as error:
        if isinstance(error, RequestError):
            raise
        raise RequestError(400, "无法读取图片，请重新选择文件。") from error


class Detector:
    def __init__(self):
        self.labels = json.loads((WEB / "labels.json").read_text(encoding="utf-8"))
        if len(self.labels) != 87 or any(not isinstance(name, str) or not name for name in self.labels):
            raise ValueError("Expected 87 OVCOD-D class names")
        self.graphs = OrderedDict()
        self.models = {
            model_id: model
            for model_id, model in MODELS.items()
            if all(path.is_file() for path in self.model_files(model_id, model))
        }
        if not self.models:
            raise FileNotFoundError("Place at least one supported model BIN under models/; see docs/rdk.md")
        self.default_model = next(iter(self.models))
        self.prompt_encoder = None
        self.custom_prompts = prompt_encoder_available()

    def graph(self, model_id):
        if model_id in self.graphs:
            self.graphs.move_to_end(model_id)
            return self.graphs[model_id]
        if len(self.graphs) >= MODEL_CACHE_SIZE:
            # Release the least recently used BPU graph before allocating the next one.
            self.graphs.popitem(last=False)
        if model_id in BASELINES:
            graph = BaselineDetector(BASELINES[model_id], self.labels)
        elif model_id in CLASSIC_MODELS:
            graph = ClassicDetector(model_id)
        else:
            graph = BoardGraph(self.models[model_id].path)
        self.graphs[model_id] = graph
        return graph

    @staticmethod
    def model_files(model_id, model):
        if model_id in BASELINES:
            return BASELINES[model_id].assets
        if model_id in CLASSIC_MODELS:
            return model.path, COCO_LABELS
        return (model.path,)

    def detect(self, model_id, confidence, limit, data, content_type, prompts=None):
        original = load_image(data, content_type)
        return self.detect_frame(model_id, confidence, limit, original, prompts)

    def detect_frame(self, model_id, confidence, limit, original, prompts=None):
        board = self.graph(model_id)
        model = self.models[model_id]
        started = perf_counter()
        prompt_ms = None
        if prompts is not None:
            if self.prompt_encoder is None:
                self.prompt_encoder = PromptEncoder()
            prompt_started = perf_counter()
            try:
                embeddings = self.prompt_encoder.encode(prompts)
            except ValueError as error:
                raise RequestError(400, str(error)) from error
            prompt_ms = round((perf_counter() - prompt_started) * 1000, 1)
            detections, model_ms = board.detect(original, confidence, embeddings)
            labels = prompts
        elif model_id in BASELINES or model_id in CLASSIC_MODELS:
            detections, model_ms = board.detect(original, confidence)
            labels = board.labels
        else:
            padded, transform = preprocess(original)
            logits, distributions, times = infer(board, padded)
            detections = decode_sparse(logits, distributions, transform, original.shape, confidence)
            model_ms = times["model_ms"]
            labels = self.labels
        height, width = original.shape[:2]
        return {
            "model": model.name,
            "model_id": model_id,
            "precision": model.precision,
            "confidence": confidence,
            **({"prompts": prompts, "prompt_encoding_ms": prompt_ms} if prompts is not None else {}),
            "image": {"width": width, "height": height},
            "inference_ms": round(model_ms, 1),
            "processing_ms": round((perf_counter() - started) * 1000, 1),
            "total_detections": len(detections),
            "detections": [
                {
                    "class_id": item["cls"],
                    "label": labels[item["cls"]],
                    "score": item["score"],
                    "bbox_xyxy": item["xyxy"],
                }
                for item in detections[:limit]
            ],
        }


class Server(ThreadingHTTPServer):
    request_queue_size = 12

    def __init__(self, address, allowed, worker, detector, camera=None):
        self.camera = camera
        self.allowed = allowed
        self.worker = worker
        self.detector = detector
        self.slots = BoundedSemaphore(8)
        self.assets = {
            url: ((WEB / filename).read_bytes(), mime)
            for url, (filename, mime) in STATIC.items()
            if url in {"/", "/style.css", "/app.js"} or (WEB / filename).is_file()
        }
        self.clips = {
            f"/clips/{name}.mp4": WEB / f"clips/{name}.mp4" for name in CLIPS
            if f"/clips/{name}.jpg" in self.assets and (WEB / f"clips/{name}.mp4").is_file()
        }
        super().__init__(address, Handler)

    def verify_request(self, request, client_address):
        ip = ip_address(client_address[0])
        return ip.is_loopback or ip in self.allowed

    def process_request(self, request, client_address):
        request.settimeout(12)
        if self.slots.acquire(blocking=False):
            try:
                return super().process_request(request, client_address)
            except BaseException:
                self.slots.release()
                raise
        try:
            request.sendall(b"HTTP/1.0 503 Service Unavailable\r\nContent-Length: 0\r\n\r\n")
        except OSError:
            pass
        finally:
            self.shutdown_request(request)

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


class Handler(BaseHTTPRequestHandler):
    server_version = "SDDF"
    sys_version = ""

    def reply(self, status, content, mime):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; img-src 'self' blob: data:; media-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(content)

    def json_reply(self, status, result):
        data = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        self.reply(status, data.encode("utf-8"), "application/json; charset=utf-8")

    def log_request(self, code="-", size="-"):
        # Keep user prompts out of the access log.
        self.log_message('"%s %s %s" %s %s', self.command, urlsplit(self.path).path,
                         self.request_version, code, size)

    def camera_allowed(self):
        # SSH forwarding terminates on loopback. Reject LAN and DNS-rebound requests.
        host = self.headers.get("Host", "").lower().split(":")[0]
        return (self.server.camera is not None and ip_address(self.client_address[0]).is_loopback
                and host in {"127.0.0.1", "localhost"})

    def do_GET(self):
        path = urlsplit(self.path).path
        if path in self.server.assets:
            content, mime = self.server.assets[path]
            self.reply(200, content, mime)
        elif path in self.server.clips:
            self.reply(200, self.server.clips[path].read_bytes(), "video/mp4")
        elif path == "/api/health":
            details = {
                model_id: {
                    "name": model.name,
                    "precision": model.precision,
                    "vocabulary": model.vocabulary,
                    "confidence": DEFAULT_CONFIDENCE,
                }
                for model_id, model in self.server.detector.models.items()
            }
            for model_id in details:
                if model_id not in CLASSIC_MODELS:
                    details[model_id]["prompts"] = self.server.detector.labels
            if "yolo-world" in details:
                details["yolo-world"]["custom_prompts"] = self.server.detector.custom_prompts
            self.json_reply(200, {
                "status": "ready",
                "board_camera": self.camera_allowed(),
                "device": "RDK X5 BPU",
                "models": list(details),
                "default_model": self.server.detector.default_model,
                "model_details": details,
                "sample_urls": [url for url in self.server.assets if url.endswith(".jpg") and not url.startswith("/clips/")],
                "clip_urls": list(self.server.clips),
            })
        else:
            self.json_reply(404, {"error": "找不到这个地址。"})

    do_HEAD = do_GET

    def do_POST(self):
        target = urlsplit(self.path)
        if target.path not in {"/api/detect", "/api/camera/frame"}:
            return self.json_reply(404, {"error": "找不到这个地址。"})
        camera = target.path == "/api/camera/frame"
        if camera and (not self.camera_allowed() or self.headers.get("X-SDDF-Camera") != "1"
                       or self.headers.get("Sec-Fetch-Site", "same-origin") != "same-origin"):
            return self.json_reply(403, {"error": "请从本机 SSH 转发入口使用 RDK 摄像头。"})
        try:
            return self.run_detection(target.query, camera)
        except CameraError as error:
            self.json_reply(503, {"error": str(error)})
        except RequestError as error:
            self.json_reply(error.status, {"error": str(error)})
        except TimeoutError:
            self.json_reply(408, {"error": "接收图片超时，请重试。"})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            logging.exception("Detection failed")
            self.json_reply(500, {"error": "检测失败，请重试。"})

    def run_detection(self, query, camera=False):
        try:
            params = parse_qs(query, keep_blank_values=True, max_num_fields=4)
            if set(params) - {"model", "confidence", "limit", "prompts"} or any(len(v) != 1 for v in params.values()):
                raise ValueError
            detector = self.server.detector
            model_id = params.get("model", [detector.default_model])[0]
            if model_id not in detector.models:
                raise ValueError
            confidence = float(params.get("confidence", [DEFAULT_CONFIDENCE])[0])
            limit = int(params.get("limit", ["5"])[0])
        except ValueError as error:
            raise RequestError(400, "模型、置信度或显示框数无效。") from error
        if not 0.001 <= confidence <= 1 or not 1 <= limit <= 300:
            raise RequestError(400, "模型、置信度或显示框数超出范围。")
        prompts = None
        if "prompts" in params:
            if model_id != "yolo-world":
                raise RequestError(400, "自定义提示词仅适用于 YOLO-World。")
            if not self.server.detector.custom_prompts:
                raise RequestError(503, "YOLO-World 文本编码器未安装。")
            try:
                prompts = parse_prompts(params["prompts"][0])
            except ValueError as error:
                raise RequestError(400, str(error)) from error
        if camera:
            frame = self.server.camera.frame()
            pending = self.server.worker.submit(
                detector.detect_frame, model_id, confidence, limit, frame, prompts
            )
            ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
            result = pending.result()
            if not ok:
                raise CameraError("无法编码摄像头画面。")
            result["jpeg"] = base64.b64encode(jpeg).decode("ascii")
            return self.json_reply(200, result)
        content_type = self.headers.get_content_type()
        if content_type not in FORMATS:
            raise RequestError(415, "请上传 JPEG、PNG 或 WebP 原始图片。")
        lengths = self.headers.get_all("Content-Length", [])
        if self.headers.get("Transfer-Encoding") or len(lengths) != 1 or len(lengths[0]) > 12 or not lengths[0].isdigit():
            raise RequestError(411, "请求需要有效的 Content-Length。")
        size = int(lengths[0])
        if size > MAX_BYTES:
            raise RequestError(413, "图片文件超过 12 MiB。")
        data = self.rfile.read(size)
        if not data or len(data) != size:
            raise RequestError(400, "图片上传不完整。")
        # Create and call the BPU runtime on the same worker, one request at a time.
        result = self.server.worker.submit(
            self.server.detector.detect, model_id, confidence, limit, data, content_type, prompts
        ).result()
        self.json_reply(200, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--camera", default="/dev/video0", help="V4L2 RGB device, or 'off'")
    parser.add_argument("--allow", type=ip_network, default=ip_network("127.0.0.0/8"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cv2.setNumThreads(2)
    detector = Detector()
    with ThreadPoolExecutor(max_workers=1) as worker:
        worker.submit(detector.graph, detector.default_model).result()
        camera = None if args.camera == "off" else Camera(args.camera)
        with Server((args.host, args.port), args.allow, worker, detector, camera) as server:
            logging.info("Serving on %s:%d", args.host, args.port)
            server.serve_forever()


if __name__ == "__main__":
    main()
