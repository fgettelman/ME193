"""
Laptop side: publish a command to Snow-Q and time the reply.

    python3 tools/send_cmd.py "/status"
    python3 tools/send_cmd.py 'Type "Hi" on the LED matrix and then send back on MQTT on topic fiona message "I am done"'
    python3 tools/send_cmd.py --n 20 --gap 3 "write Hi on the LED matrix and then tell me over MQTT that it is done"
    python3 tools/send_cmd.py --n 10 --gap 3 "llm: write Hi on the LED matrix and then tell me over MQTT that it is done"
    python3 tools/send_cmd.py --listen          # just print everything Snow-Q says (replies, status, debug)

End-to-end latency = publish -> first reply on the reply topic. With --n it prints
median/p95 and the board's own breakdown (queue / LLM prompt / generation / exec)
from the debug topic, ready to paste into MEASUREMENTS.md.
"""

import argparse
import json
import os
import statistics
import sys
import threading
import time

try:
    import paho.mqtt.client as mqtt
except ImportError:
    sys.exit(f"This Python ({sys.executable}) doesn't have paho-mqtt.\n"
             "Fix: run  deactivate  (leave the venv) and try again, or install it here:\n"
             f"  {sys.executable} -m pip install 'paho-mqtt>=2.0'")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "unoq_app", "python"))
import settings as S  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?")
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--gap", type=float, default=3.0, help="seconds between repeats (board rate limit is 2 s)")
    ap.add_argument("--timeout", type=float, default=60)
    ap.add_argument("--reply-topic", default=S.REPLY_TOPIC)
    ap.add_argument("--listen", action="store_true")
    a = ap.parse_args()

    got = threading.Event()
    box = {"reply": None, "t": 0, "debug": None}
    ready = threading.Event()

    def on_connect(c, u, f, rc, p=None):
        c.subscribe([(a.reply_topic, 0), (S.DEBUG_TOPIC, 0)] + ([(S.STATUS_TOPIC, 0)] if a.listen else []))
        ready.set()

    def on_message(c, u, m):
        text = m.payload.decode(errors="replace")
        if a.listen:
            print(f"{time.strftime('%H:%M:%S')} [{m.topic}] {text}")
            return
        if m.topic == S.DEBUG_TOPIC:
            try:
                d = json.loads(text)
                if "total_ms" in d:
                    box["debug"] = d
            except ValueError:
                pass
            return
        if box["reply"] is None:
            box["reply"], box["t"] = text, time.perf_counter()
            got.set()

    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, transport="websockets")
    c.ws_set_options(path=S.WS_PATH)
    c.on_connect, c.on_message = on_connect, on_message
    c.connect(S.BROKER, S.PORT, 30)
    c.loop_start()
    if not ready.wait(10):
        raise SystemExit("couldn't connect to the broker")
    if a.listen or not a.cmd:
        print(f"listening on {a.reply_topic}, {S.STATUS_TOPIC}, {S.DEBUG_TOPIC} (Ctrl+C to stop)")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            return

    lat, breakdowns = [], []
    for i in range(a.n):
        got.clear()
        box.update(reply=None, debug=None)
        t0 = time.perf_counter()
        c.publish(S.CMD_TOPIC, a.cmd)
        if got.wait(a.timeout):
            ms = (box["t"] - t0) * 1000
            lat.append(ms)
            time.sleep(0.5)                      # debug JSON follows the reply
            d = box["debug"] or {}
            breakdowns.append(d)
            llm = d.get("llm", {})
            extra = ""
            if d:
                extra = f" | path={d.get('path')} queue={d.get('queue_ms')}ms"
                if llm:
                    extra += (f" prompt={llm.get('prompt_ms')}ms gen={llm.get('gen_ms')}ms "
                              f"({llm.get('gen_tokens')} tok)")
                extra += f" exec={d.get('exec_ms')}ms" + ("" if d.get("ok") else f" ERROR {d.get('error')}")
            print(f"[{i + 1}/{a.n}] {ms:7.0f} ms  <- {box['reply']!r}{extra}")
            if d.get("plan") and d.get("path") == "llm" and a.n == 1:
                print("        plan: " + " -> ".join(
                    f"{s['skill']}({', '.join(f'{k}={v}' for k, v in s['args'].items())})"
                    for s in d["plan"]["steps"]))
        else:
            print(f"[{i + 1}/{a.n}] no reply within {a.timeout} s")
        if i < a.n - 1:
            time.sleep(a.gap)
    if len(lat) > 1:
        lat.sort()
        p95 = lat[min(len(lat) - 1, int(round(0.95 * len(lat))) - 1)]
        print(f"\nn={len(lat)}/{a.n}  median {statistics.median(lat):.0f} ms  p95 {p95:.0f} ms  "
              f"min {lat[0]:.0f}  max {lat[-1]:.0f}")
        llms = [b["llm"] for b in breakdowns if b.get("llm")]
        if llms:
            med = lambda k: statistics.median([x.get(k) or 0 for x in llms])  # noqa: E731
            print(f"board breakdown (median): prompt {med('prompt_ms'):.0f} ms ({med('prompt_tokens'):.0f} tok), "
                  f"generation {med('gen_ms'):.0f} ms ({med('gen_tokens'):.0f} tok, {med('gen_tps'):.1f} tok/s), "
                  f"exec {statistics.median([b.get('exec_ms') or 0 for b in breakdowns]):.0f} ms")


if __name__ == "__main__":
    main()
