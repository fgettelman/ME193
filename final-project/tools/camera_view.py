"""
See what Snow-Q's camera sees, with the neural net's person boxes, on the laptop.

    python3 tools/camera_view.py                 # q or Esc closes the window
    python3 tools/camera_view.py --host 10.247.137.90

Opens automatically when the final-project folder is opened in VS Code (.vscode/tasks.json).
It can be started before the board or the app: it keeps retrying and shows a grey screen
until frames arrive, and reconnects by itself after a redeploy or reboot.

How it stays private: frames go over SSH (encrypted, only this laptop's key), never over MQTT
or the internet. The board only saves frames while this viewer is open (it touches a flag file
every ~0.3 s); 10 s after the window closes the board stops writing them.

Window: green box = a person close enough to count as "near", orange = a person further away.
Top bar: detector fps, ms per frame, near yes/no, visitor count. "DETECTOR PAUSED" = the LLM is
thinking (the camera net pauses so the LLM gets the CPU). A grey CAMERA OFF screen = no new
frames for 3 s (app stopped, camera unplugged, or the board is busy).
"""

import argparse
import os
import subprocess
import sys
import threading
import time

try:
    import cv2
    import numpy as np
except ImportError:
    sys.exit(f"This Python ({sys.executable}) doesn't have OpenCV.\n"
             "Fix: run  deactivate  (leave the venv) and try again, or install it here:\n"
             f"  {sys.executable} -m pip install opencv-python numpy")

LIVE = "~/ArduinoApps/snow-q/python/live"
REMOTE = f"""D={LIVE}; mkdir -p $D
while true; do
  touch $D/viewer_on
  if [ -f $D/frame.jpg ] && cp $D/frame.jpg /tmp/snowq_view.jpg 2>/dev/null; then
    echo "FRAME $(stat -c '%s %Y' /tmp/snowq_view.jpg) $(date +%s)"; cat /tmp/snowq_view.jpg
  else
    echo "NOFRAME $(date +%s)"
  fi
  sleep 0.3
done"""


def _saved_host(default):
    """Board IP found by tools/class_start.py (.board_host), else the default."""
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', ".board_host")) as f:
            return f.read().strip() or default
    except OSError:
        return default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=_saved_host("10.247.137.90"))
    ap.add_argument("--scale", type=float, default=2.0)
    a = ap.parse_args()

    latest = {"img": None, "age": None, "t": 0.0, "err": "connecting to the board..."}
    state = {"proc": None, "stop": False}

    def read_stream(proc):
        f = proc.stdout
        while True:
            line = f.readline()
            if not line:
                return
            parts = line.decode(errors="replace").split()
            if not parts:
                continue
            if parts[0] == "FRAME" and len(parts) == 4:
                size, mtime, now = int(parts[1]), int(parts[2]), int(parts[3])
                data = f.read(size)
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    latest.update(img=img, age=now - mtime, t=time.time(), err=None)
            elif parts[0] == "NOFRAME":
                latest.update(age=None, t=time.time(), err="board is up, waiting for Snow-Q's camera (app starting?)")

    def reader():
        # Keeps (re)connecting, so the window can be opened before the board or the app is up
        # and survives board reboots / redeploys.
        while not state["stop"]:
            proc = subprocess.Popen(["ssh", "-o", "ConnectTimeout=5", "-o", "ServerAliveInterval=5",
                                     "-o", "ServerAliveCountMax=2", f"arduino@{a.host}", REMOTE],
                                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            state["proc"] = proc
            read_stream(proc)
            proc.kill()
            if state["stop"]:
                return
            latest["err"] = f"board not reachable at {a.host}, retrying... (is it on? laptop on Tufts_Robot?)"
            time.sleep(3)

    threading.Thread(target=reader, daemon=True).start()
    win = "Snow-Q camera (q to close)"
    cv2.namedWindow(win)
    try:
        while True:
            img, age = latest["img"], latest["age"]
            stale = img is None or age is None or age > 3 or time.time() - latest["t"] > 3
            if img is not None:
                show = cv2.resize(img, None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_LINEAR)
            else:
                show = np.zeros((int(240 * a.scale), int(320 * a.scale), 3), np.uint8)
            if stale:
                show = (show * 0.35).astype(np.uint8)
                cv2.putText(show, "CAMERA OFF", (20, show.shape[0] // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.6,
                            (60, 60, 255), 3)
                msg = latest["err"] or (f"last frame {age} s old" if age is not None else "waiting for frames")
                cv2.putText(show, msg, (20, show.shape[0] // 2 + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (255, 255, 255), 1)
            else:
                cv2.circle(show, (show.shape[1] - 18, 40), 8, (0, 0, 255), -1)     # red "on air" dot
            cv2.imshow(win, show)
            k = cv2.waitKey(50) & 0xFF
            if k in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        state["stop"] = True
        if state["proc"]:
            state["proc"].kill()
        cv2.destroyAllWindows()
        subprocess.run(["ssh", f"arduino@{a.host}", f"rm -f {LIVE}/viewer_on {LIVE}/frame.jpg"],
                       stderr=subprocess.DEVNULL)
        print("viewer closed; the board stopped saving frames")


if __name__ == "__main__":
    main()
