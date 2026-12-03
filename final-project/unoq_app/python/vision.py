"""
Camera + person-detection neural net (MobileNet-SSD, Caffe, run by OpenCV's dnn module).

Why MobileNet-SSD: ~23 MB, a real CNN detector with a "person" class, runs through
OpenCV (already in the app container: vault-lock used cv2 there), no extra
runtime to install. ~0.1-0.3 s/frame on the A53 at 300x300, so 3 fps uses about
one core and leaves the rest for the LLM. Rejected: YOLO-nano (needs onnxruntime
or ultralytics in the container), HOG (not a neural net), App Lab detection
brick (unverified on this board, and less to explain in the report).

"Close" = the biggest person box covers >= NEAR_AREA of the frame for
NEAR_FRAMES frames in a row. "Left" = no person for LEAVE_S seconds.
Frames never leave the board; camera_snapshot only saves to snapshots/ here.
"""

from __future__ import annotations

import glob
import json
import os
import threading
import time

import settings as S

try:
    import cv2
except ImportError:
    cv2 = None

HERE = os.path.dirname(os.path.abspath(__file__))
PROTO = os.path.join(HERE, S.MODEL_DIR, "deploy.prototxt")
WEIGHTS = os.path.join(HERE, S.MODEL_DIR, "mobilenet_iter_73000.caffemodel")
SNAP_DIR = os.path.join(HERE, "snapshots")
PERSON = 15                       # VOC class id used by this MobileNet-SSD


class Vision:
    def __init__(self, world, debug=None):
        self.world = world
        self.debug = debug or (lambda d: None)    # fn(dict) for /debug vision
        self.cap = None
        self.net = None
        self.frame = None
        self.snap_req = threading.Event()
        self.snap_done = threading.Event()
        self.snap_path = None
        self.near_run = 0

    def open_camera(self):
        # The board has codec /dev/video0-1 that aren't cameras: try the USB webcam by id first.
        devices = sorted(glob.glob("/dev/v4l/by-id/usb-*-video-index0")) + sorted(glob.glob("/dev/video*"))
        for dev in devices or [0]:
            cap = cv2.VideoCapture(dev, cv2.CAP_V4L2) if isinstance(dev, str) else cv2.VideoCapture(dev)
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, S.CAM_W)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, S.CAM_H)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ok, frame = cap.read()
            if ok and frame is not None:
                print(f"camera: {dev} {frame.shape[1]}x{frame.shape[0]}")
                return cap
            cap.release()
        return None

    def detect(self, frame):
        """-> list of (conf, area_fraction) for people."""
        blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 0.007843, (300, 300), 127.5)
        self.net.setInput(blob)
        out = self.net.forward()                 # (1, 1, N, 7): _, class, conf, x0, y0, x1, y1
        people = []
        for d in out[0, 0]:
            if int(d[1]) == PERSON and d[2] >= S.PERSON_CONF:
                x0, y0, x1, y1 = [min(max(float(v), 0.0), 1.0) for v in d[3:7]]
                people.append((float(d[2]), (x1 - x0) * (y1 - y0)))
        return people

    def snapshot(self, timeout=3.0):
        self.snap_done.clear()
        self.snap_req.set()
        if not self.snap_done.wait(timeout):
            raise RuntimeError("camera didn't give a frame")
        return self.snap_path

    def run(self):
        w = self.world
        if cv2 is None:
            w.cam = "no OpenCV"
            return
        cv2.setNumThreads(S.CV_THREADS)
        if not (os.path.exists(PROTO) and os.path.exists(WEIGHTS)):
            w.cam = "no model (deploy.py --models)"
            return
        try:
            self.net = cv2.dnn.readNetFromCaffe(PROTO, WEIGHTS)
        except Exception as e:
            w.cam = f"model error {e}"
            return
        period = 1.0 / S.CAM_FPS
        n, t_rate = 0, time.monotonic()
        while True:
            if self.cap is None:
                self.cap = self.open_camera()
                if self.cap is None:
                    w.cam = "not found"
                    time.sleep(3)
                    continue
            t0 = time.monotonic()
            # Drop stale buffered frames so we see "now", then use the newest.
            self.cap.grab()
            ok, frame = self.cap.read()
            if not ok or frame is None:
                w.cam = "lost"
                self.cap.release()
                self.cap = None
                time.sleep(1)
                continue
            if self.snap_req.is_set():
                os.makedirs(SNAP_DIR, exist_ok=True)
                self.snap_path = os.path.join(SNAP_DIR, time.strftime("snap_%H%M%S.jpg"))
                cv2.imwrite(self.snap_path, frame)
                for old in sorted(glob.glob(os.path.join(SNAP_DIR, "snap_*.jpg")))[:-5]:
                    os.remove(old)              # keep the last 5 only
                self.snap_req.clear()
                self.snap_done.set()
            ti = time.monotonic()
            people = self.detect(frame)
            infer_ms = (time.monotonic() - ti) * 1000
            area = max((a for _, a in people), default=0.0)
            conf = max((c for c, _ in people), default=0.0)
            now = time.monotonic()
            with w.lock:
                w.cam, w.people, w.area, w.conf = "ok", len(people), area, conf
                w.infer_ms = 0.8 * w.infer_ms + 0.2 * infer_ms if w.infer_ms else infer_ms
                if people:
                    w.last_seen = now
                self.near_run = self.near_run + 1 if area >= S.NEAR_AREA else 0
                if not w.near and self.near_run >= S.NEAR_FRAMES:
                    w.near = True
                    w.visitors += 1
                    w.events.put("arrived")
                elif w.near and now - w.last_seen > S.LEAVE_S:
                    w.near = False
                    w.events.put("left")
            n += 1
            if now - t_rate >= 5:
                w.fps = n / (now - t_rate)
                n, t_rate = 0, now
            self.debug({"people": len(people), "area": round(area, 3), "conf": round(conf, 2),
                        "infer_ms": round(infer_ms), "near": w.near, "fps": round(w.fps, 2)})
            time.sleep(max(0.0, period - (time.monotonic() - t0)))


def bench(frames=30):
    """Detector speed on synthetic frames (python3 vision.py on the board)."""
    import numpy as np
    from core import World
    v = Vision(World())
    v.net = cv2.dnn.readNetFromCaffe(PROTO, WEIGHTS)
    img = (np.random.rand(S.CAM_H, S.CAM_W, 3) * 255).astype("uint8")
    v.detect(img)
    t = time.monotonic()
    for _ in range(frames):
        v.detect(img)
    ms = (time.monotonic() - t) / frames * 1000
    print(json.dumps({"detector_ms_per_frame": round(ms, 1), "max_fps": round(1000 / ms, 1)}))


if __name__ == "__main__":
    bench()
