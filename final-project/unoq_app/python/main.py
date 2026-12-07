"""
Snow-Q on the UNO Q (Linux side). Started by App Lab / deploy.py.

    MQTT  ws://test.mosquitto.org:8080  ME193/q/fiona/cmd  -> core.Snow -> Bridge -> sketch
"""

import json
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from arduino.app_utils import App, Bridge        # noqa: E402  (only exists on the board)

import core                                       # noqa: E402
import hw as H                                    # noqa: E402
import settings as S                              # noqa: E402
from llm import LLM                               # noqa: E402
from mqtt_link import Link                        # noqa: E402
from vision import Vision                         # noqa: E402

print("Snow-Q starting")
hw = H.HW(Bridge)
world = core.World()
snow = None


def vision_debug(d):
    if snow and snow.debug == "vision":
        link.publish(S.DEBUG_TOPIC, json.dumps(d))


vision = Vision(world, debug=vision_debug)
llm = LLM()
link = Link(lambda text, t: snow.on_message(text, t))
snow = core.Snow(hw, link.publish, llm=llm, vision=vision)
vision.world = snow.world = world

try:
    hw.imu_cfg(S.TAP_MG, S.TAP_MAX_MS, S.TILT_DEG)
    print("MCU:", hw.imu_info())
except Exception as e:
    print(f"MCU not answering yet: {e}")

link.start()
threading.Thread(target=snow.worker, daemon=True, name="worker").start()
threading.Thread(target=vision.run, daemon=True, name="vision").start()


def llm_keeper():
    """Find the LLM server, warm its prompt cache, re-find it if it restarts."""
    warmed = None
    while True:
        u = llm.find()
        if u and warmed != u:
            try:
                t = time.monotonic()
                # Fills the system-prompt cache; result ignored. Cold, the ~1000-token system
                # prompt takes over a minute at ~13 tok/s on the A53s, so wait long enough.
                world.pause.set()                 # detector off while the LLM warms up
                try:
                    llm.plan("wave once", timeout=300)
                finally:
                    world.pause.clear()
                print(f"LLM {llm.model} at {u}, warm-up {time.monotonic() - t:.1f} s")
                warmed = u
                llm.warm.set()
            except Exception as e:
                print(f"LLM warm-up failed: {e}")
        elif not u:
            warmed = None
            llm.warm.clear()
        time.sleep(15)


def heartbeat():
    while True:
        try:
            link.publish(S.STATUS_TOPIC, snow.heartbeat())
        except Exception as e:
            print(f"heartbeat error: {e}")
        time.sleep(S.HEARTBEAT_S)


threading.Thread(target=llm_keeper, daemon=True, name="llm").start()
threading.Thread(target=heartbeat, daemon=True, name="heartbeat").start()

next_t = time.monotonic()
last_print = 0.0


def loop():
    global next_t, last_print
    snow.tick()
    now = time.monotonic()
    if now - last_print > 30:
        last_print = now
        print(snow.status_line())
    next_t += 1.0 / S.POLL_HZ
    time.sleep(max(0.0, next_t - time.monotonic()))
    if time.monotonic() - next_t > 1:
        next_t = time.monotonic()


App.run(user_loop=loop)
