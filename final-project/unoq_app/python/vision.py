"""
Camera + person-detection neural net: SSD-MobileNet-v1 (COCO, ONNX model zoo) run by onnxruntime.

Why: ~29 MB, a real CNN detector with a "person" class, CPU-only. First choice was
the Caffe MobileNet-SSD through OpenCV's dnn module, but the App Lab container's
OpenCV 4.13 is built WITHOUT dnn and is pinned (pip can't replace it), so the
same detector family runs through onnxruntime instead; OpenCV only grabs frames.
Rejected: YOLO-nano (bigger runtime), HOG (not a neural net), App Lab detection
brick (unverified on this board). ~3 fps leaves most of the CPU for the LLM.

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

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")   # no warning spam while the webcam is unplugged
try:
    import cv2
except ImportError:
    cv2 = None
try:
    import onnxruntime as ort
except ImportError:
    ort = None
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, S.MODEL_DIR, "ssd_mobilenet_v1_12.onnx")
SNAP_DIR = os.path.join(HERE, "snapshots")
# Live view for the laptop (tools/camera_view.py). Frames are written here ONLY while the
# viewer keeps touching LIVE_FLAG (it does, over SSH, every ~0.3 s); 10 s without a touch = stop.
# They are read only over SSH by the owner's key: never MQTT, never the internet.
LIVE_DIR = os.path.join(HERE, "live")
LIVE_FLAG = os.path.join(LIVE_DIR, "viewer_on")
LIVE_JPG = os.path.join(LIVE_DIR, "frame.jpg")
PERSON = 1                        # COCO class id for "person" in this model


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

    def load(self):
        so = ort.SessionOptions()
        so.intra_op_num_threads = S.CV_THREADS          # leave cores for the LLM
        self.net = ort.InferenceSession(MODEL, so, providers=["CPUExecutionProvider"])
        self.inp = self.net.get_inputs()[0].name
        self.outs = {}
        for o in self.net.get_outputs():                # names differ between exports: match by meaning
            for key in ("boxes", "classes", "scores", "num"):
                if key in o.name:
                    self.outs[key] = o.name

    def detect(self, frame):
        """-> list of (conf, area_fraction, (x0, y0, x1, y1) normalized) for people. frame: BGR uint8."""
        rgb = cv2.cvtColor(cv2.resize(frame, (300, 300)), cv2.COLOR_BGR2RGB)
        res = self.net.run([self.outs[k] for k in ("boxes", "classes", "scores", "num")],
                           {self.inp: rgb[np.newaxis].astype(np.uint8)})
        boxes, classes, scores, num = res
        people = []
        for i in range(int(num[0])):
            if int(classes[0][i]) == PERSON and scores[0][i] >= S.PERSON_CONF:
                y0, x0, y1, x1 = [min(max(float(v), 0.0), 1.0) for v in boxes[0][i]]
                people.append((float(scores[0][i]), (x1 - x0) * (y1 - y0), (x0, y0, x1, y1)))
        return people

    def viewer_on(self):
        try:
            return time.time() - os.path.getmtime(LIVE_FLAG) < 10
        except OSError:
            return False

    def write_live(self, frame, people, label):
        """Annotated frame for the laptop viewer: person boxes, near/far, fps."""
        img = frame.copy()
        h, wd = img.shape[:2]
        w = self.world
        for conf, area, (x0, y0, x1, y1) in people:
            near = area >= S.NEAR_AREA
            col = (0, 200, 0) if near else (0, 200, 255)
            cv2.rectangle(img, (int(x0 * wd), int(y0 * h)), (int(x1 * wd), int(y1 * h)), col, 2)
            cv2.putText(img, f"person {conf:.2f} area {area:.2f}", (int(x0 * wd) + 3, max(12, int(y0 * h) - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)
        top = f"{label} | {w.fps:.1f} fps | {w.infer_ms:.0f} ms | near={'YES' if w.near else 'no'} | visitors {w.visitors}"
        cv2.rectangle(img, (0, 0), (wd, 16), (0, 0, 0), -1)
        cv2.putText(img, top, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
        cv2.putText(img, time.strftime("%H:%M:%S"), (wd - 62, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        os.makedirs(LIVE_DIR, exist_ok=True)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok:
            tmp = LIVE_JPG + ".tmp"
            with open(tmp, "wb") as f:
                f.write(buf.tobytes())
            os.replace(tmp, LIVE_JPG)          # atomic: the viewer never reads half a frame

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
        cv2.setNumThreads(1)
        if ort is None:
            w.cam = "no onnxruntime"
            return
        if not os.path.exists(MODEL):
            w.cam = "no model (deploy.py --models)"
            return
        try:
            self.load()
        except Exception as e:
            w.cam = f"model error {e}"
            return
        period = 1.0 / S.CAM_FPS
        n, t_rate = 0, time.monotonic()
        while True:
            if w.pause.is_set():                         # LLM is thinking: give it the CPU
                if self.cap is not None and self.viewer_on():
                    self.cap.grab()
                    ok, frame = self.cap.read()
                    if ok and frame is not None:
                        self.write_live(frame, [], "DETECTOR PAUSED (LLM thinking)")
                    time.sleep(0.4)
                else:
                    time.sleep(0.1)
                continue
            if self.cap is None:
                self.cap = self.open_camera()
                if self.cap is None:
                    w.cam = "not found"
                    time.sleep(10)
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
            area = max((p[1] for p in people), default=0.0)
            conf = max((p[0] for p in people), default=0.0)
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
            if self.viewer_on():
                self.write_live(frame, people, "LIVE person detector")
            n += 1
            if now - t_rate >= 5:
                w.fps = n / (now - t_rate)
                n, t_rate = 0, now
            self.debug({"people": len(people), "area": round(area, 3), "conf": round(conf, 2),
                        "infer_ms": round(infer_ms), "near": w.near, "fps": round(w.fps, 2)})
            time.sleep(max(0.0, period - (time.monotonic() - t0)))


def bench(frames=30):
    """Detector speed on synthetic frames (python3 vision.py on the board)."""
    from core import World
    v = Vision(World())
    v.load()
    print("outputs:", v.outs)
    img = (np.random.rand(S.CAM_H, S.CAM_W, 3) * 255).astype("uint8")
    v.detect(img)
    t = time.monotonic()
    for _ in range(frames):
        v.detect(img)
    ms = (time.monotonic() - t) / frames * 1000
    print(json.dumps({"detector_ms_per_frame": round(ms, 1), "max_fps": round(1000 / ms, 1)}))


if __name__ == "__main__":
    bench()
