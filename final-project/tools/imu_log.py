"""
Stage 6: log the hat IMU (10 Hz, from the board's debug topic) to CSV and score tap detection.

    python3 tools/imu_log.py --out results/imu_taps.csv
        Press ENTER each time you TAP the hat, type b+ENTER for a non-tap BUMP/handling.
        Ctrl+C to finish: prints a confusion matrix (detected taps vs your labels, 1 s window).
    python3 tools/imu_log.py --drift 300 --out results/yaw_drift.csv
        Leave the snowman still for 300 s: prints yaw drift in deg/min.

Turns /debug imu on at the start and off at the end.
"""

import argparse
import csv
import json
import os
import sys
import threading
import time

import paho.mqtt.client as mqtt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "unoq_app", "python"))
import settings as S  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/imu_log.csv")
    ap.add_argument("--drift", type=float, help="seconds to record at rest")
    a = ap.parse_args()
    rows, labels = [], []
    ready = threading.Event()

    def on_connect(c, u, f, rc, p=None):
        c.subscribe(S.DEBUG_TOPIC)
        ready.set()

    def on_message(c, u, m):
        try:
            d = json.loads(m.payload)
        except ValueError:
            return
        if "amag" in d:
            d["t_laptop"] = time.time()
            rows.append(d)

    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, transport="websockets")
    c.ws_set_options(path=S.WS_PATH)
    c.on_connect, c.on_message = on_connect, on_message
    c.connect(S.BROKER, S.PORT, 30)
    c.loop_start()
    ready.wait(10)
    c.publish(S.CMD_TOPIC, "/debug imu")
    try:
        if a.drift:
            print(f"Recording {a.drift:.0f} s at rest. Don't touch the snowman.")
            time.sleep(a.drift)
        else:
            print("ENTER = I tapped the hat now;  b ENTER = bump/handling (not a tap);  Ctrl+C = done")
            while True:
                s = input()
                labels.append((time.time(), "bump" if s.strip().lower().startswith("b") else "tap"))
                print(f"  {labels[-1][1]} #{len(labels)}")
    except (KeyboardInterrupt, EOFError):
        pass
    c.publish(S.CMD_TOPIC, "/debug off")
    time.sleep(0.5)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    keys = ["t_laptop", "t", "amag", "peak", "tilt", "yaw", "pitch", "roll", "taps"]
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} samples -> {a.out}")
    if not rows:
        return
    if a.drift:
        dt = (rows[-1]["t_laptop"] - rows[0]["t_laptop"]) / 60
        d = rows[-1]["yaw"] - rows[0]["yaw"]
        print(f"yaw drift: {d:+.1f} deg over {dt:.1f} min = {d / dt:+.2f} deg/min; "
              f"tilt range {min(r['tilt'] for r in rows):.1f}-{max(r['tilt'] for r in rows):.1f} deg")
        return
    # detections = times the board's tap counter went up
    det = [r["t_laptop"] for p, r in zip(rows, rows[1:]) if r["taps"] > p["taps"]]
    used = set()
    tp = fn = fp_bump = tn_bump = 0
    for t, kind in labels:
        hit = next((i for i, d in enumerate(det) if i not in used and -0.3 <= d - t <= 1.2), None)
        if hit is not None:
            used.add(hit)
        if kind == "tap":
            tp, fn = tp + (hit is not None), fn + (hit is None)
        else:
            fp_bump, tn_bump = fp_bump + (hit is not None), tn_bump + (hit is None)
    extra = len(det) - len(used)
    print("\n| | detected tap | not detected |\n|---|---|---|")
    print(f"| real tap | {tp} | {fn} |\n| bump/handling | {fp_bump} | {tn_bump} |")
    print(f"unlabelled detections (false triggers): {extra}")
    peaks = sorted(r["peak"] for r in rows)
    print(f"|a|-1g peak per 0.1 s: median {peaks[len(peaks) // 2]:.2f} g, max {peaks[-1]:.2f} g "
          f"(threshold {S.TAP_MG / 1000:.2f} g)")


if __name__ == "__main__":
    main()
