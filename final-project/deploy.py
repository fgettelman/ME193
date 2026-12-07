"""
Put Snow-Q on the UNO Q over SSH (same approach as vault-lock/deploy.py).

    python3 deploy.py                    # upload unoq_app/ and (re)start the app (sketch recompiles: ~1 min)
    python3 deploy.py --models           # once: upload the person detector (models/ -> board)
    python3 deploy.py --setup-llm        # once: install llama.cpp + Qwen2.5-0.5B on the board, start it
    python3 deploy.py --setup-llm --all  # ... plus Llama-3.2-1B and Qwen2.5-1.5B for the Stage 2 comparison
    python3 deploy.py --llm status       # or: start | stop | use qwen2.5-1.5b  (prints load time + RSS)
    python3 deploy.py --logs             # follow the app's output
    python3 deploy.py --start / --stop
    python3 deploy.py --check-camera
    python3 deploy.py --host 10.247.137.130   # if the board's IP changed

The laptop must be on Tufts_Robot Wi-Fi (same as vault-lock). The SSH key is already on the board.
"""

import argparse
import io
import os
import subprocess
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.join(HERE, "unoq_app")
def _saved_host(default):
    """Board IP found by tools/class_start.py (.board_host), else the default."""
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '.', ".board_host")) as f:
            return f.read().strip() or default
    except OSError:
        return default


BOARD_HOST = _saved_host("10.247.137.90")
APP_ID = "user:snow-q"
REMOTE_DIR = "~/ArduinoApps/snow-q"
CONTAINER = "snow-q-main-1"
OTHER_APPS = ["user:step-counter", "user:gait-identifier", "user:campus-nav", "user:vault-lock"]
SKIP = ("__pycache__", "snapshots", "models", "live")   # models go up once with --models


def app_tarball():
    def keep(info):
        name = os.path.basename(info.name)
        if name in SKIP or (name.startswith(".") and name != "."):
            return None
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        return info
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", format=tarfile.USTAR_FORMAT) as tar:
        tar.add(APP_DIR, arcname=".", filter=keep)
    return buf.getvalue()


def ssh(host, command, stdin=None, tty=False):
    args = ["ssh"] + (["-t"] if tty else []) + [f"arduino@{host}", command]
    return subprocess.run(args, input=stdin).returncode


def stop_others():
    return "".join(f"arduino-app-cli app stop {a} >/dev/null 2>&1; " for a in OTHER_APPS)


def deploy(host):
    print(f"Uploading unoq_app/ to {host}, then restarting Snow-Q (the sketch recompiles: about a minute)")
    # Snow-Q becomes the board's default app (starts on boot). Otherwise the old default
    # (Campus Nav) starts at boot and fights Snow-Q for the microcontroller.
    remote = (f"mkdir -p {REMOTE_DIR} && tar -xzf - -C {REMOTE_DIR} 2>/dev/null"
              f" && {stop_others()}"
              f" arduino-app-cli app stop {APP_ID} >/dev/null 2>&1;"
              f" out=$(arduino-app-cli app start {APP_ID} 2>&1);"
              f" echo \"$out\" | grep -iE 'error|started|fail' | grep -v 'decode loop';"
              f" if echo \"$out\" | grep -q 'Failed uploading'; then"
              f"   echo 'UPLOAD TO THE MICROCONTROLLER FAILED (another app or App Lab flashing at the same time?)';"
              f"   exit 3; fi;"
              f" arduino-app-cli properties set default {REMOTE_DIR.replace('~', '/home/arduino')} >/dev/null 2>&1;"
              f" sleep 20; docker logs --tail 15 {CONTAINER} 2>&1")
    return ssh(host, remote, stdin=app_tarball()) == 0


def upload_models(host):
    files = ["ssd_mobilenet_v1_12.onnx"]
    for f in files:
        if not os.path.exists(os.path.join(HERE, "models", f)):
            raise SystemExit(f"models/{f} missing: see README (curl lines under 'Person detector')")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for f in files:
            tar.add(os.path.join(HERE, "models", f), arcname=f)
    print("Uploading SSD-MobileNet ONNX (29 MB) to the board ...")
    return ssh(host, f"mkdir -p {REMOTE_DIR}/python/models && tar -xf - -C {REMOTE_DIR}/python/models"
                     f" && ls -la {REMOTE_DIR}/python/models", stdin=buf.getvalue()) == 0


def setup_llm(host, everything):
    with open(os.path.join(HERE, "setup", "llm.sh"), "rb") as f:
        script = f.read()
    print("Copying setup/llm.sh to ~/snowq/llm.sh and installing (downloads ~0.5 GB, more with --all) ...")
    if ssh(host, "mkdir -p ~/snowq && cat > ~/snowq/llm.sh && chmod +x ~/snowq/llm.sh", stdin=script):
        return False
    if ssh(host, f"~/snowq/llm.sh install {'all' if everything else ''}", tty=True):
        return False
    return ssh(host, "~/snowq/llm.sh start") == 0


def main():
    ap = argparse.ArgumentParser(description="Deploy Snow-Q to the UNO Q over SSH")
    ap.add_argument("--host", default=BOARD_HOST)
    ap.add_argument("--logs", action="store_true")
    ap.add_argument("--start", action="store_true")
    ap.add_argument("--stop", action="store_true")
    ap.add_argument("--models", action="store_true")
    ap.add_argument("--setup-llm", action="store_true")
    ap.add_argument("--all", action="store_true", help="with --setup-llm: all three models")
    ap.add_argument("--llm", nargs="+", metavar="ARG", help="start | stop | status | use <model>")
    ap.add_argument("--check-camera", action="store_true")
    a = ap.parse_args()
    h = a.host

    if a.logs:
        try:
            ssh(h, f"docker logs -f --tail 40 {CONTAINER}")
        except KeyboardInterrupt:
            pass
    elif a.stop:
        ssh(h, f"arduino-app-cli app stop {APP_ID}")
    elif a.start:
        ssh(h, f"{stop_others()} arduino-app-cli app start {APP_ID}")
    elif a.models:
        if not upload_models(h):
            raise SystemExit("upload failed: is the board on and on Tufts_Robot?")
    elif a.setup_llm:
        if not setup_llm(h, a.all):
            raise SystemExit("LLM setup failed (see above)")
    elif a.llm:
        cmd = a.llm[0]
        if cmd == "use" and len(a.llm) > 1:
            ssh(h, f"~/snowq/llm.sh start {a.llm[1]}")
        else:
            ssh(h, f"~/snowq/llm.sh {cmd}")
    elif a.check_camera:
        ssh(h, "echo 'On the board:'; ls -l /dev/v4l/by-id/ 2>&1; "
               f"echo 'Inside the app:'; docker exec {CONTAINER} sh -c 'ls /dev/video* 2>&1 | head;"
               " python3 -c \"import cv2; print(\\\"opencv\\\", cv2.__version__, \\\"dnn\\\", hasattr(cv2, \\\"dnn\\\"))\"'")
    else:
        if not deploy(h):
            raise SystemExit("Deploy failed. Is the board on, and is the laptop on Tufts_Robot?")
        print("\nDone. Watch it:  python3 deploy.py --logs    Talk to it:  python3 tools/send_cmd.py /status")


if __name__ == "__main__":
    main()
