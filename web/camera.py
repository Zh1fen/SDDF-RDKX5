"""On-demand V4L2 RGB capture. Keep only the latest frame and release on idle."""
from threading import Condition, Thread
from time import monotonic

import cv2


class CameraError(Exception):
    pass


class Camera:
    def __init__(self, device):
        self.device = device
        self.condition = Condition()
        self.running = False
        self.latest = None
        self.deadline = 0
        self.error = None

    def frame(self):
        with self.condition:
            if not self.running:
                self.running = True
                self.error = None
                Thread(target=self._capture, daemon=True, name="rgb-camera").start()
            self.deadline = monotonic() + 4
            self.condition.wait_for(lambda: self.latest is not None or not self.running, timeout=4)
            if self.latest is None:
                raise CameraError(self.error or "摄像头响应超时，请检查 USB 连接。")
            self.deadline = monotonic() + 1.5
            return self.latest

    def _capture(self):
        cap = cv2.VideoCapture()
        error = None
        try:
            if not cap.open(self.device, cv2.CAP_V4L2):
                raise CameraError("打不开 RDK 摄像头，请检查设备连接、占用和 video 组权限。")
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
            while True:
                ok, frame = cap.read()
                if not ok:
                    raise CameraError("RDK 摄像头采集失败，请检查设备后重试。")
                with self.condition:
                    if monotonic() >= self.deadline:
                        break
                    self.latest = frame
                    self.condition.notify_all()
        except CameraError as exc:
            error = str(exc)
        except cv2.error:
            error = "摄像头不支持当前采集格式。"
        finally:
            cap.release()
            with self.condition:
                self.latest = None
                self.error = error
                self.running = False
                self.condition.notify_all()
