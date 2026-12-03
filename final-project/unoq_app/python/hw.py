"""
Linux -> MCU calls (Arduino Bridge RPC). One lock, so threads never interleave calls.

Every sketch function takes ONE int and returns an int or a String: that is the
only Bridge signature our earlier apps (vault-lock, campus-nav) proved on this
board, so multi-field commands are packed into one int (see sketch.ino).

FakeHW has the same methods and runs on a laptop (unit tests, dry runs).
"""

from __future__ import annotations

import threading
import time

import settings as S

ICON_IDS = {"snowflake": 0, "heart": 1, "smile": 2, "tree": 3, "check": 4, "question": 5,
            "bang": 6, "none": 7}
SCARF_MODES = {"off": 0, "solid": 1, "glow": 2, "twinkle": 3, "fade_in": 4, "fade_out": 5}
SPEED_IDS = {"slow": 0, "med": 1, "fast": 2}
SIGN_MS_PER_COL = {"slow": 110, "med": 75, "fast": 45}

POLL_FIELDS = ["seq", "taps", "estops", "safe", "imu_ok", "calibrating", "tilt", "yaw", "pitch",
               "roll", "amag", "peak", "servo", "sign_busy", "wd_trips"]


def color_mask(colors):
    if "all" in colors:
        return 0xFF
    m = 0
    for i, c in enumerate(S.SCARF_COLORS):
        if c in colors:
            m |= 1 << i
    return m


def pack_text(text):
    """4 ASCII chars per int (7 bits each), so text goes over the proven int-only RPC."""
    out = []
    b = [ord(c) & 0x7F for c in text]
    for i in range(0, len(b), 4):
        v = 0
        for j, c in enumerate(b[i:i + 4]):
            v |= c << (7 * j)
        out.append(v)
    return out


class HW:
    def __init__(self, bridge):
        self.bridge = bridge
        self.lock = threading.Lock()
        self.fails = 0

    def call(self, name, arg=None):
        with self.lock:
            try:
                r = self.bridge.call(name) if arg is None else self.bridge.call(name, int(arg))
                self.fails = 0
                return r
            except Exception:
                self.fails += 1
                raise

    # --- sign (LED matrix) ---
    def sign_text(self, text, speed="med"):
        """Shows text; returns seconds until one full pass has been shown."""
        self.call("sign_clear", 0)
        for v in pack_text(text):
            self.call("sign_push", v)
        ms = SIGN_MS_PER_COL[speed]
        r = int(self.call("sign_show", ms))         # sketch returns the pass time in ms
        return r / 1000.0

    def sign_icon(self, name):
        self.call("sign_icon", ICON_IDS[name])

    # --- scarf (plain LEDs) ---
    def scarf(self, mode, colors=("all",), speed="med", duration_s=0):
        code = (SCARF_MODES[mode] | (SPEED_IDS[speed] << 4) | (color_mask(colors) << 8)
                | (min(int(duration_s), 255) << 16))
        self.call("scarf", code)

    # --- arm (servo) ---
    def arm_set(self, deg):
        return int(self.call("arm_set", deg))       # sketch returns the clamped target

    def arm_wave(self, times):
        return float(self.call("arm_wave", times)) / 1000.0   # seconds the wave takes

    def arm_pos(self):
        return int(self.call("arm_pos", 0))

    # --- IMU / status ---
    def poll(self):
        """Heartbeat for the sketch's watchdog + everything the sketch knows, in one call."""
        s = str(self.call("poll"))
        vals = s.split(",")
        out = {}
        for k, v in zip(POLL_FIELDS, vals):
            try:
                out[k] = float(v) if "." in v else int(v)
            except ValueError:
                out[k] = v
        return out

    def imu_calibrate(self):
        self.call("imu_cal", 0)

    def imu_info(self):
        return str(self.call("imu_info"))

    def imu_cfg(self, tap_mg, tap_max_ms, tilt_deg):
        self.call("cfg_tap", tap_mg)
        self.call("cfg_tapms", tap_max_ms)
        self.call("cfg_tilt", tilt_deg)

    def safe(self, on=True):
        self.call("safe", 1 if on else 0)

    def ping(self, x):
        return int(self.call("ping", x))


class FakeBridge:
    """Stands in for the sketch on a laptop. Records calls."""

    def __init__(self):
        self.calls = []
        self.state = {"tilt": 2.0, "yaw": 12.5, "pitch": 1.0, "roll": -1.5, "taps": 0, "estops": 0,
                      "safe": 0, "servo": 20}

    def call(self, name, arg=None):
        self.calls.append((name, arg))
        st = self.state
        if name == "sign_show":
            return 500
        if name == "arm_set":
            st["servo"] = max(S.ARM_MIN, min(S.ARM_MAX, arg))
            return st["servo"]
        if name == "arm_wave":
            return 10 * arg
        if name == "arm_pos":
            return st["servo"]
        if name == "ping":
            return arg
        if name == "poll":
            return (f"1,{st['taps']},{st['estops']},{st['safe']},1,0,{st['tilt']:.1f},{st['yaw']:.1f},"
                    f"{st['pitch']:.1f},{st['roll']:.1f},1.00,0.02,{st['servo']},0,0")
        if name == "imu_info":
            return "fake MPU-6050"
        return 1


def fake_hw():
    return HW(FakeBridge())


def measure_rpc(hw, n=50):
    """Bridge round-trip latency (ms) for MEASUREMENTS.md: n pings."""
    ts = []
    for i in range(n):
        t0 = time.perf_counter()
        hw.ping(i)
        ts.append((time.perf_counter() - t0) * 1000)
    ts.sort()
    return {"n": n, "median_ms": round(ts[n // 2], 2), "p95_ms": round(ts[int(n * 0.95) - 1], 2),
            "min_ms": round(ts[0], 2), "max_ms": round(ts[-1], 2)}
