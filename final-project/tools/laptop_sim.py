"""
Run Snow-Q's brain on the laptop with a FAKE board (no hardware), connected to the
real MQTT broker. Good for testing MQTT + routing + /status before the board is on.

    python3 tools/laptop_sim.py                      # fast path + controls only
    python3 tools/laptop_sim.py --llm http://127.0.0.1:8085   # plus an llama-server you started

Don't run this while the real board is running: both would answer.
"""

import argparse
import os
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "unoq_app", "python"))

import core  # noqa: E402
import hw as H  # noqa: E402
import settings as S  # noqa: E402
from llm import LLM  # noqa: E402
from mqtt_link import Link  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--llm", help="llama-server URL")
a = ap.parse_args()

llm = LLM([a.llm]) if a.llm else None
if llm and not llm.find():
    print("LLM not reachable; continuing without it")
snow = None
link = Link(lambda text, t: snow.on_message(text, t), client_id=f"snowq-sim-{os.getpid()}")
snow = core.Snow(H.fake_hw(), lambda t, m: (print(f"  -> [{t}] {m}"), link.publish(t, m)), llm=llm)
link.start()
threading.Thread(target=snow.worker, daemon=True).start()
print(f"Simulated Snow-Q listening on {S.CMD_TOPIC} (Ctrl+C to stop)")
try:
    while True:
        snow.tick()
        time.sleep(0.1)
except KeyboardInterrupt:
    pass
