"""
Pre-class check: does Snow-Q answer the instructor's test exactly as the assignment says?

    python3 tools/class_check.py              # about 30 s; prints PASS/FAIL per check

Acts like an outside MQTT client (the instructor): plain paho over WebSockets to
ws://test.mosquitto.org:8080, publishes to ME193/q/fiona/cmd, listens on topic "fiona".
It does not use any Snow-Q code, so it tests what the instructor will see.

Checks:
  1. /status            -> a reply starting "RUNNING" with the state
  2. the instructor's exact command -> "I am done" on topic fiona (and "Hi" on the matrix: look!)
  3. /status sent WHILE that command runs -> answers right away and says what it's doing
  4. same command with a different reply topic -> reply arrives on that topic
"""

import sys
import threading
import time
import uuid

try:
    import paho.mqtt.client as mqtt
except ImportError:
    sys.exit(f"This Python ({sys.executable}) doesn't have paho-mqtt: run  deactivate  and try again, "
             f"or  {sys.executable} -m pip install 'paho-mqtt>=2.0'")

NAME = "fiona"
HOST, PORT = "test.mosquitto.org", 8080
CMD = f"ME193/q/{NAME}/cmd"
INSTRUCTOR = f'Type "Hi" on the LED matrix and then send back on MQTT on topic {NAME} message "I am done"'
ALT_TOPIC = f"{NAME}_check_{uuid.uuid4().hex[:6]}"      # a topic nobody else uses

got = []                     # (time, topic, text)
cv = threading.Condition()


def on_message(c, u, m):
    with cv:
        got.append((time.monotonic(), m.topic, m.payload.decode(errors="replace")))
        cv.notify_all()


def wait_for(pred, since, timeout):
    end = time.monotonic() + timeout
    with cv:
        while True:
            for t, topic, text in got:
                if t >= since and pred(topic, text):
                    return t, topic, text
            left = end - time.monotonic()
            if left <= 0:
                return None
            cv.wait(left)


def main():
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"class-check-{uuid.uuid4().hex[:8]}",
                    transport="websockets")
    c.ws_set_options(path="/")
    c.on_message = on_message
    print(f"connecting to ws://{HOST}:{PORT} ...")
    c.connect(HOST, PORT, keepalive=30)
    c.loop_start()
    time.sleep(1.0)
    c.subscribe([(NAME, 0), (ALT_TOPIC, 0)])
    time.sleep(1.0)
    results = []

    def check(name, ok, detail):
        results.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")

    # 1. /status
    t0 = time.monotonic()
    c.publish(CMD, "/status")
    r = wait_for(lambda tp, tx: tp == NAME and tx.startswith("RUNNING"), t0, 10)
    check("/status", bool(r), f"{(r[0] - t0) * 1000:.0f} ms: {r[2]}" if r else "no RUNNING reply in 10 s "
          "(board on? Snow-Q app running? give it ~2 min after power-up)")

    # 2 + 3. instructor command, with /status in the middle
    time.sleep(2.5)                                    # Snow-Q accepts 1 command per 2 s
    t0 = time.monotonic()
    c.publish(CMD, INSTRUCTOR)
    time.sleep(0.6)
    t1 = time.monotonic()
    c.publish(CMD, "/status")
    s = wait_for(lambda tp, tx: tp == NAME and tx.startswith("RUNNING"), t1, 10)
    check("/status while busy", bool(s) and "BUSY" in s[2],
          f"{(s[0] - t1) * 1000:.0f} ms: {s[2]}" if s else "no reply")
    r = wait_for(lambda tp, tx: tp == NAME and tx.strip() == "I am done", t0, 20)
    check("instructor command", bool(r), f"'I am done' on topic {NAME} after {(r[0] - t0) * 1000:.0f} ms "
          "(did the matrix show Hi?)" if r else f"no 'I am done' on {NAME} in 20 s")

    # 4. a different reply topic
    time.sleep(2.5)
    t0 = time.monotonic()
    c.publish(CMD, INSTRUCTOR.replace(f"on topic {NAME} ", f"on topic {ALT_TOPIC} "))
    r = wait_for(lambda tp, tx: tp == ALT_TOPIC and tx.strip() == "I am done", t0, 20)
    check("reply on another topic", bool(r), f"'I am done' on {ALT_TOPIC} after {(r[0] - t0) * 1000:.0f} ms"
          if r else "no reply on the named topic")

    c.loop_stop()
    c.disconnect()
    print(f"\n{sum(results)}/{len(results)} passed" + ("  -> ready for class" if all(results) else ""))
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
