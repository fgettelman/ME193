"""
"Run the final project app": get Snow-Q ready for class/demo in one command.

    python3 tools/class_start.py            # about 1-3 min; ends with READY or what to fix
    python3 tools/class_start.py --no-camera

Steps:
  1. find the board (last known IP, else scan the laptop's subnet for the UNO Q "ourduino")
     and save its IP in .board_host (deploy.py and camera_view.py use it too)
  2. make sure the LLM server and the Snow-Q app are running (starts them if not)
  3. wait until /status over MQTT says the LLM is warm
  4. run tools/class_check.py: the instructor's exact command + /status (4 checks)
  5. open the camera viewer window
Needs the laptop on the same Wi-Fi as the board (Tufts_Robot) for steps 1-2 and 5; MQTT steps work anywhere.
"""

import argparse
import os
import re
import socket
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
HOST_FILE = os.path.join(ROOT, ".board_host")
DEFAULT_HOST = "10.247.137.90"
APP_ID = "user:snow-q"
PY = sys.executable

try:
    import paho.mqtt.client as mqtt
except ImportError:
    sys.exit(f"This Python ({sys.executable}) doesn't have paho-mqtt: run  deactivate  and try again, "
             f"or  {sys.executable} -m pip install 'paho-mqtt>=2.0'")


def say(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def ssh(host, cmd, timeout=60):
    return subprocess.run(["ssh", "-o", "ConnectTimeout=5", "-o", "BatchMode=yes",
                           "-o", "StrictHostKeyChecking=accept-new", f"arduino@{host}", cmd],
                          capture_output=True, text=True, timeout=timeout)


def is_snowq_board(host):
    try:
        r = ssh(host, "test -d ~/ArduinoApps/snow-q && hostname", timeout=15)
        return r.returncode == 0
    except subprocess.TimeoutExpired:
        return False


def port_open(ip, port=22, t=0.7):
    try:
        with socket.create_connection((ip, port), timeout=t):
            return True
    except OSError:
        return False


def laptop_subnet():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))        # no packet is sent; just picks the Wi-Fi interface
        ip = s.getsockname()[0]
    except OSError:
        return None
    finally:
        s.close()
    return ip.rsplit(".", 1)[0]


def find_board():
    tried = []
    for h in ([open(HOST_FILE).read().strip()] if os.path.exists(HOST_FILE) else []) + [DEFAULT_HOST]:
        if h and h not in tried:
            tried.append(h)
            say(f"looking for the board at {h} ...")
            if port_open(h, t=3) and is_snowq_board(h):
                return h
    net = laptop_subnet()
    if not net:
        return None
    say(f"not there: scanning {net}.0/24 for the UNO Q (a few seconds) ...")
    with ThreadPoolExecutor(64) as ex:
        ips = [f"{net}.{i}" for i in range(1, 255)]
        open_ips = [ip for ip, ok in zip(ips, ex.map(port_open, ips)) if ok and ip not in tried]
    for ip in open_ips:
        if is_snowq_board(ip):
            return ip
    return None


def status(timeout=8):
    """One /status round trip over MQTT -> reply text or None."""
    got = threading.Event()
    out = {}

    def on_msg(c, u, m):
        t = m.payload.decode(errors="replace")
        if t.startswith("RUNNING"):
            out["t"] = t
            got.set()

    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"class-start-{uuid.uuid4().hex[:8]}",
                    transport="websockets")
    c.ws_set_options(path="/")
    c.on_message = on_msg
    try:
        c.connect("test.mosquitto.org", 8080, keepalive=30)
    except OSError as e:
        say(f"can't reach the MQTT broker: {e} (laptop online?)")
        return None
    c.loop_start()
    c.subscribe("fiona")
    time.sleep(1.0)
    c.publish("ME193/q/fiona/cmd", "/status")
    got.wait(timeout)
    c.loop_stop()
    c.disconnect()
    return out.get("t")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-camera", action="store_true")
    a = ap.parse_args()
    problems = []

    # 1. board
    host = find_board()
    if host:
        with open(HOST_FILE, "w") as f:
            f.write(host + "\n")
        say(f"board found at {host}")
        # 2. LLM server + app
        r = ssh(host, "systemctl --user is-active snowq-llm")
        if r.stdout.strip() != "active":
            say("LLM server not running: starting it ...")
            ssh(host, "systemctl --user start snowq-llm", timeout=120)
        r = ssh(host, "arduino-app-cli app ps")
        if not re.search(r"user:snow-q\s+running", r.stdout):
            say("Snow-Q app not running: starting it (about 1 min) ...")
            r = ssh(host, f"arduino-app-cli app start {APP_ID}", timeout=600)
            if "started successfully" not in r.stdout + r.stderr:
                problems.append("the app didn't start: " + (r.stdout + r.stderr).strip()[-300:])
        else:
            say("Snow-Q app is running")
    else:
        say("couldn't find the board over SSH (laptop on Tufts_Robot? board powered for 2 min?)")
        say("trying MQTT anyway: if the board is up, the app may already be running")

    # 3. wait for a warm LLM
    say("waiting for Snow-Q to answer /status with a warm LLM ...")
    end, last = time.monotonic() + 240, None
    while time.monotonic() < end:
        last = status()
        if last and "llm=ok" in last:
            break
        time.sleep(5)
    if not last:
        problems.append("no /status reply over MQTT in 4 min")
    elif "llm=ok" not in last:
        problems.append(f"LLM not ready yet: {last}")
    else:
        say(f"status: {last}")

    # 4. the instructor's test
    if not problems:
        say("running the instructor's test (tools/class_check.py) ...")
        r = subprocess.run([PY, os.path.join(HERE, "class_check.py")])
        if r.returncode != 0:
            problems.append("class_check.py failed (see above)")

    # 5. camera
    if host and not a.no_camera:
        subprocess.Popen([PY, os.path.join(HERE, "camera_view.py"), "--host", host],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        say("camera viewer opened (q closes it)")

    print()
    if problems:
        print("NOT READY:\n  - " + "\n  - ".join(problems))
        sys.exit(1)
    print("READY FOR CLASS: Snow-Q is running and passed the instructor's test.\n"
          "  send commands:  tools/mqtt_pub -t ME193/q/fiona/cmd -m '/status'\n"
          "  watch replies:  tools/mqtt_sub -t fiona -v -T")


if __name__ == "__main__":
    main()
