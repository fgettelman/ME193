"""
Snow-Q's brain: state machine, command worker, skills, autonomous behaviors.

Threads (all daemon):
  MQTT thread   -> Snow.on_message(): /status and /stop answered right here, never wait
  worker        -> one command at a time: fast path or LLM -> validate -> execute
  tick (10 Hz)  -> polls the MCU (= watchdog heartbeat), reacts to tap / tilt / button / visitors
  vision        -> camera + person detector, updates Snow.world

Priority: /stop and button > safety (tilt) > MQTT command in progress > autonomous behaviors.
"""

from __future__ import annotations

import json
import queue
import threading
import time

import plan as P
import router
import settings as S

IDLE, BUSY, REACTING, SAFE_STOP, ERROR = "IDLE", "BUSY", "REACTING", "SAFE_STOP", "ERROR"
SAFE_REASONS = {0: "", 1: "knocked over", 2: "watchdog (Linux went quiet)", 3: "button e-stop",
                4: "/stop"}


class World:
    """What the camera knows. Written by vision, read by everyone."""

    def __init__(self):
        self.lock = threading.Lock()
        self.cam = "starting"
        self.fps = 0.0
        self.infer_ms = 0.0
        self.people = 0
        self.area = 0.0
        self.conf = 0.0
        self.near = False
        self.last_seen = 0.0
        self.visitors = 0
        self.events = queue.Queue()        # "arrived" / "left"
        # Set while the LLM generates: the detector pauses, because llama.cpp slows ~6x
        # (8.8 -> 1.5 tok/s, measured) when the CNN competes for the 4 cores.
        self.pause = threading.Event()


class Snow:
    def __init__(self, hw, publish, llm=None, vision=None):
        self.hw, self.publish_raw, self.llm, self.vision = hw, publish, llm, vision
        self.world = vision.world if vision else World()
        self.t0 = time.monotonic()
        self.lock = threading.Lock()
        self.state, self.task, self.step = IDLE, "", (0, 0, "")
        self.cancel = threading.Event()
        self.queue = queue.Queue(maxsize=S.QUEUE_MAX)
        self.last_cmd_t = 0.0
        self.last = {}                     # timing of the last command (for MEASUREMENTS.md)
        self.p = {}                        # latest MCU poll
        self.prev = {}
        self.bridge_ok = True
        self.sign_until = 0.0
        self.sign_idle = False
        self.react_until = 0.0
        self.debug = ""                    # "" | imu | vision
        self.taps_total = 0
        self.greet_pending = 0.0          # arrival seen while busy: greet when free
        self.skills = {name: getattr(self, "sk_" + name) for name in P.SKILLS}
        self.exe = P.Executor(self.skills, self)

    # ------------------------------------------------------------------ status
    def set_state(self, st, task=None):
        with self.lock:
            self.state = st
            if task is not None:
                self.task = task
            if st != BUSY:
                self.step = (0, 0, "")

    def on_step(self, i, n, skill):
        with self.lock:
            self.step = (i, n, skill)

    def uptime(self):
        s = int(time.monotonic() - self.t0)
        return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"

    def status_line(self):
        with self.lock:
            st, task, (i, n, sk) = self.state, self.task, self.step
        w = self.world
        parts = ["RUNNING", f"state={st}"]
        if st in (BUSY, SAFE_STOP, ERROR, REACTING) and task:
            parts.append(f'task="{task}"')
        if st == BUSY and n:
            parts.append(f"step {i}/{n} ({sk})")
        elif st == BUSY and sk:
            parts.append(sk)                     # e.g. "thinking (LLM)"
        parts.append(f"uptime {self.uptime()}")
        llm_ok = self.llm and self.llm.url
        warming = llm_ok and getattr(self.llm, "warm", None) is not None and not self.llm.warm.is_set()
        parts.append(f"llm={('warming up ' if warming else 'ok ') + self.llm.model if llm_ok else 'offline'}")
        parts.append(f"cam={w.cam} {w.fps:.1f}fps")
        parts.append(f"near={'yes' if w.near else 'no'} visitors={w.visitors}")
        if self.p:
            parts.append(f"tilt={self.p.get('tilt', 0):.0f}deg yaw={self.p.get('yaw', 0):.0f}deg")
        if not self.bridge_ok:
            parts.append("MCU=not answering")
        return " | ".join(parts)

    def heartbeat(self):
        with self.lock:
            st, task, step = self.state, self.task, self.step
        w = self.world
        return json.dumps({"running": True, "state": st, "task": task, "step": list(step[:2]),
                           "skill": step[2], "uptime_s": int(time.monotonic() - self.t0),
                           "llm": self.llm.model if self.llm and self.llm.url else None,
                           "cam": w.cam, "fps": round(w.fps, 1), "near": w.near,
                           "people": w.people, "visitors": w.visitors, "taps": self.taps_total,
                           "imu": {k: self.p.get(k) for k in ("tilt", "yaw", "pitch", "roll")},
                           "mcu_ok": self.bridge_ok, "last": self.last})

    def publish(self, topic, msg):
        self.publish_raw(topic, msg)

    # ----------------------------------------------------------- MQTT entry
    def on_message(self, text, t_recv=None):
        """Called in the MQTT thread. Must return fast."""
        t_recv = t_recv or time.monotonic()
        kind, payload = router.classify(text)
        if kind == "reject":
            self.publish(S.REPLY_TOPIC, f"Ignored: {payload}")
            return
        if kind == "control":
            self.control(*payload)
            return
        now = time.monotonic()
        if now - self.last_cmd_t < S.CMD_MIN_GAP_S:
            self.publish(S.REPLY_TOPIC, f"Too fast: one command per {S.CMD_MIN_GAP_S:.0f} s, please")
            return
        self.last_cmd_t = now
        try:
            self.queue.put_nowait((kind, payload, text, t_recv))
        except queue.Full:
            self.publish(S.REPLY_TOPIC, "Busy: try again in a moment (/status to see what I'm doing)")
            return
        if self.state == BUSY:
            self.publish(S.REPLY_TOPIC, f"Queued behind: {self.task}")

    def control(self, cmd, arg):
        if cmd == "status":
            self.publish(S.REPLY_TOPIC, self.status_line())
        elif cmd == "stop":
            self.estop("/stop")
            self.publish(S.REPLY_TOPIC, "STOPPED: plan cancelled, arm to rest, scarf off")
        elif cmd == "resume":
            self.try_call(self.hw.safe, False)
            self.set_state(IDLE, "")
            self.publish(S.REPLY_TOPIC, "Resumed")
        elif cmd == "help":
            self.publish(S.REPLY_TOPIC, "Ask me in words (e.g. 'wave twice then tell me your yaw'). "
                         "Also: /status /stop /resume /bench /debug imu|vision|off, 'llm: <cmd>' forces the LLM")
        elif cmd == "debug":
            self.debug = arg if arg in ("imu", "vision") else ""
            self.publish(S.REPLY_TOPIC, f"debug -> {S.DEBUG_TOPIC}: {self.debug or 'off'}")
        elif cmd == "bench":
            threading.Thread(target=self._bench, daemon=True).start()
        elif cmd == "test":
            if self.state != IDLE:
                self.publish(S.REPLY_TOPIC, f"Not idle ({self.state}); /stop first")
            else:
                threading.Thread(target=self._selftest, args=(arg,), daemon=True).start()

    def _selftest(self, which):
        """Stage 0 bring-up checks, no LLM needed: /test sign|scarf|arm|imu|cam|all"""
        parts = ["sign", "scarf", "arm", "imu", "cam"] if which == "all" else [which]
        self.cancel.clear()
        self.set_state(BUSY, f"self-test {which}")
        try:
            for part in parts:
                self.on_step(parts.index(part) + 1, len(parts), "test " + part)
                if part == "sign":
                    self.sleep(self.hw.sign_text("HELLO SNOW-Q", "fast"))
                    for name in ("snowflake", "heart", "smile", "tree", "check", "question"):
                        self.hw.sign_icon(name)
                        self.sleep(0.8)
                    self.publish(S.REPLY_TOPIC, "test sign: scrolled HELLO SNOW-Q, then 6 icons. Did you see them?")
                elif part == "scarf":
                    for i in range(len(S.SCARF_COLORS)):           # one LED at a time, in pin order
                        if S.SCARF_COLORS[i] == "none":
                            continue                                # unused pin
                        self.hw.call("scarf", 1 | (1 << 4) | ((1 << i) << 8))
                        self.sleep(0.5)
                    self.hw.scarf("twinkle", ["all"], "fast", 0)
                    self.sleep(3)
                    self.hw.scarf("fade_in", ["all"], "med", 0)
                    self.sleep(2)
                    self.hw.scarf("off")
                    self.publish(S.REPLY_TOPIC, "test scarf: LEDs one by one (" + ",".join(f"D{p}={c}" for p, c in zip([2, 3, 4, 5, 6, 7, 8, 10], S.SCARF_COLORS) if c != "none")
                                 + "), random twinkle, fade in, off")
                elif part == "arm":
                    out = []
                    for deg in (0, 60, 120, 150, 10):                # 150 must be clamped to 120
                        got = self.hw.arm_set(deg)
                        self.sleep(1.2)
                        out.append(f"{deg}->{got} (now {self.hw.arm_pos()})")
                    self.sleep(self.hw.arm_wave(2))
                    self.publish(S.REPLY_TOPIC, "test arm: commanded->clamped (reported): " + ", ".join(out)
                                 + "; then waved twice")
                elif part == "hold":
                    # Steady outputs so wiring can be checked by eye or with a meter.
                    self.hw.scarf("solid", ["all"], "med", 0)
                    self.hw.call("diag_on", 20000)        # scarf pins fully HIGH (no PWM) for 20 s
                    got = self.hw.arm_set(90)
                    self.sleep(2.0)
                    try:
                        pins = str(self.hw.call("pins"))
                    except Exception as e:
                        pins = f"(pin readback failed: {e})"
                    self.publish(S.REPLY_TOPIC, f"test hold: ALL LEDs ON and arm at {got} deg for 20 s. "
                                 f"Pin readback: {pins}(LEDs 100% = pin driven HIGH; servo ~5-12% = pulses going out)")
                    self.sleep(18)
                    self.hw.scarf("off")
                    self.hw.arm_set(10)
                    self.publish(S.REPLY_TOPIC, "test hold: done (LEDs off, arm back to rest)")
                elif part == "imu":
                    p = self.hw.poll()
                    self.publish(S.REPLY_TOPIC, f"test imu: {self.hw.imu_info()} | tilt {p.get('tilt')} yaw {p.get('yaw')} "
                                 f"pitch {p.get('pitch')} roll {p.get('roll')} |a| {p.get('amag')} g, taps so far {p.get('taps')}")
                elif part == "cam":
                    w = self.world
                    self.publish(S.REPLY_TOPIC, f"test cam: {w.cam}, {w.fps:.1f} fps, detector {w.infer_ms:.0f} ms/frame, "
                                 f"people {w.people}, biggest box {w.area:.2f} of frame (near >= {S.NEAR_AREA})")
                else:
                    self.publish(S.REPLY_TOPIC, "usage: /test sign|scarf|arm|hold|imu|cam|all")
        except P.Cancelled:
            pass
        except Exception as e:
            self.publish(S.REPLY_TOPIC, f"test {which} failed: {type(e).__name__}: {e}")
        finally:
            if self.state == BUSY:
                self.set_state(IDLE, "")

    def _bench(self):
        from hw import measure_rpc
        try:
            r = measure_rpc(self.hw, 50)
            self.publish(S.REPLY_TOPIC, f"Bridge RPC n=50: median {r['median_ms']} ms, p95 {r['p95_ms']} ms, "
                         f"min {r['min_ms']}, max {r['max_ms']}")
            self.publish(S.DEBUG_TOPIC, json.dumps({"bench_rpc": r}))
        except Exception as e:
            self.publish(S.REPLY_TOPIC, f"bench failed: {e}")

    def estop(self, why):
        self.cancel.set()
        while not self.queue.empty():
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break
        self.try_call(self.hw.safe, True)      # sketch: servo to rest, scarf off, sign "!"
        self.set_state(SAFE_STOP, why)

    def try_call(self, fn, *a):
        try:
            return fn(*a)
        except Exception as e:
            print(f"bridge error in {getattr(fn, '__name__', fn)}: {e}")
            return None

    # ------------------------------------------------------------ worker
    def worker(self):
        while True:
            kind, payload, text, t_recv = self.queue.get()
            self.run_command(kind, payload, text, t_recv)

    def run_command(self, kind, payload, text, t_recv):
        tm = {"path": kind, "queue_ms": round((time.monotonic() - t_recv) * 1000)}
        safe = self.p.get("safe", 0)
        if safe == 1:
            self.publish(S.REPLY_TOPIC, "I'm knocked over, set me upright first")
            return
        if safe in (2, 3, 4):                   # a new command after /stop or the button clears it
            self.try_call(self.hw.safe, False)
        self.cancel.clear()
        task = text if len(text) <= 60 else text[:57] + "..."
        self.set_state(BUSY, task)
        try:
            if kind == "fast":
                plan = payload
            else:
                if not self.llm:
                    raise ConnectionError("no LLM configured")
                warm = getattr(self.llm, "warm", None)
                if warm is not None and not warm.is_set():
                    # Right after start-up the LLM is still reading its instructions (~1 min).
                    # Wait for it instead of timing out; /status shows this, /stop cancels it.
                    self.on_step(0, 0, "waiting for the LLM to warm up")
                    self.publish(S.REPLY_TOPIC, "The LLM is still warming up (about 1 min after start). "
                                 "Your command will run as soon as it's ready.")
                    end = time.monotonic() + S.LLM_WARM_WAIT_S
                    while not warm.wait(0.5):
                        if self.cancel.is_set():
                            raise P.Cancelled("stopped while waiting for the LLM")
                        if time.monotonic() > end:
                            raise TimeoutError("the LLM didn't finish warming up")
                self.on_step(0, 0, "thinking (LLM)")
                self.world.pause.set()
                try:
                    raw, lt = self.llm.plan(payload)
                finally:
                    self.world.pause.clear()
                tm["llm"] = lt
                tm["raw"] = raw[:400]
                t = time.monotonic()
                plan = P.validate(P.parse_llm_json(raw))
                plan, added = P.ensure_sign_text(payload, plan)   # small model dropped "write X on the matrix"?
                if added:
                    tm["fixed"] = "added the sign step the LLM left out"
                tm["validate_ms"] = round((time.monotonic() - t) * 1000, 2)
            tm["plan"] = plan
            if self.cancel.is_set():
                raise P.Cancelled("stopped while thinking")
            if not plan["steps"]:
                self.publish(S.REPLY_TOPIC, "Sorry, I don't know how to do that")
            else:
                t = time.monotonic()
                self.exe.run(plan, task)
                tm["exec_ms"] = round((time.monotonic() - t) * 1000)
            tm["ok"] = True
        except P.PlanError as e:
            tm["ok"], tm["error"] = False, f"invalid plan: {e}"
            self.try_call(self.hw.sign_icon, "question")
            self.sign_until = time.monotonic() + 5
            self.publish(S.REPLY_TOPIC, f"I didn't do it: invalid plan ({e})")
        except P.Cancelled as e:
            tm["ok"], tm["error"] = False, str(e)
        except Exception as e:
            tm["ok"], tm["error"] = False, f"{type(e).__name__}: {e}"
            self.publish(S.REPLY_TOPIC, f"Error: {e}")
        finally:
            tm["total_ms"] = round((time.monotonic() - t_recv) * 1000)
            tm["cmd"] = text[:120]
            self.last = {k: v for k, v in tm.items() if k not in ("raw", "plan")}
            self.publish(S.DEBUG_TOPIC, json.dumps(tm))
            if self.state == BUSY:
                self.set_state(IDLE, "")

    # ------------------------------------------------------------ skills
    def builtin(self, name):
        """Live value for {name} in a reply when no plan step read it."""
        w = self.world
        if name in ("yaw", "pitch", "roll", "tilt"):
            return round(float(self.p.get(name, 0)), 1) if self.p.get("imu_ok") else None
        if name == "accel":
            return round(float(self.p.get("amag", 0)), 2) if self.p.get("imu_ok") else None
        if name == "visitors":
            return w.visitors
        if name == "near":
            return ("yes" if w.near else "no") if w.cam == "ok" else None
        if name == "people":
            return w.people if w.cam == "ok" else None
        if name == "angle":
            return self.p.get("servo")
        return None

    def sleep(self, s):
        if self.cancel.wait(max(0.0, s)):
            raise P.Cancelled("stopped")

    def sk_sign_text(self, ctx, a):
        dur = self.hw.sign_text(a["text"], a["speed"])
        self.sign_until = time.monotonic() + max(S.SIGN_HOLD_S, dur)
        self.sign_idle = False
        self.sleep(min(dur, 12))                # the reply comes after it has been shown

    def sk_sign_icon(self, ctx, a):
        self.hw.sign_icon(a["name"])
        self.sign_until = time.monotonic() + S.SIGN_HOLD_S
        self.sign_idle = a["name"] == "snowflake"

    def sk_scarf(self, ctx, a):
        self.hw.scarf(a["mode"], a["colors"], a["speed"], a["duration_s"])

    def sk_arm_wave(self, ctx, a):
        self.sleep(self.hw.arm_wave(a["times"]))

    def sk_arm_set(self, ctx, a):
        got = self.hw.arm_set(a["angle"])
        self.sleep(1.0)
        return got

    def sk_imu_read(self, ctx, a):
        p = self.hw.poll()
        if not p.get("imu_ok"):
            raise RuntimeError("IMU not connected: " + self.hw.imu_info())
        return round(float(p["amag" if a["field"] == "accel" else a["field"]]), 2 if a["field"] == "accel" else 1)

    def sk_imu_calibrate(self, ctx, a):
        self.hw.imu_calibrate()
        self.sleep(0.3)
        for _ in range(40):
            if not self.hw.poll().get("calibrating"):
                break
            self.sleep(0.1)
        return self.hw.imu_info()

    def sk_presence(self, ctx, a):
        w = self.world
        if w.cam != "ok":
            raise RuntimeError(f"camera {w.cam}")
        return "yes" if w.near else ("someone far away" if w.people else "no")

    def sk_visitor_count(self, ctx, a):
        return self.world.visitors

    def sk_camera_snapshot(self, ctx, a):
        if not self.vision:
            raise RuntimeError("no camera")
        return self.vision.snapshot()

    def sk_wait(self, ctx, a):
        self.sleep(a["seconds"])

    def sk_mqtt_reply(self, ctx, a):
        self.publish(a["topic"], a["msg"])

    # ------------------------------------------------------------ behaviors
    def greet(self, now):
        """Camera NN saw a person come close: scarf fades on, sign says HI!, arm waves."""
        print(f"visitor #{self.world.visitors}: person near (area {self.world.area:.2f}) -> wave")
        self.try_call(self.hw.scarf, "fade_in", S.WARM_COLORS, "med", 0)
        self.try_call(self.hw.sign_text, "HI!", "med")
        wave_s = self.try_call(self.hw.arm_wave, S.GREET_WAVES) or 0
        self.sign_until, self.sign_idle = now + 8, False
        self.set_state(REACTING, "saying hi to a visitor")
        self.react_until = now + max(4.0, wave_s)

    # ------------------------------------------------------------ tick (10 Hz)
    def tick(self):
        try:
            p = self.hw.poll()
            self.bridge_ok = True
        except Exception as e:
            if self.bridge_ok:
                print(f"MCU poll failed: {e}")
            self.bridge_ok = False
            return
        prev, self.prev, self.p = self.p, self.p, p
        if not prev:
            return
        now = time.monotonic()
        busy = self.state == BUSY

        # safety (from the sketch, which already acted on its own)
        if p.get("safe") != prev.get("safe"):
            code = p.get("safe", 0)
            if code == 1:
                self.cancel.set()
                self.set_state(SAFE_STOP, "knocked over")
                self.publish(S.REPLY_TOPIC, f"ALERT: Snow-Q was knocked over (tilt {p.get('tilt', 0):.0f} deg). "
                             "Arm to rest, scarf off.")
            elif code == 2:
                self.set_state(SAFE_STOP, SAFE_REASONS[2])
            elif code == 0 and self.state == SAFE_STOP:
                if prev.get("safe") == 1:
                    self.publish(S.REPLY_TOPIC, "Snow-Q is upright again")
                self.set_state(IDLE, "")
        if p.get("estops", 0) > prev.get("estops", 0):
            self.estop("button e-stop")
            self.publish(S.REPLY_TOPIC, "STOPPED by the button")

        safe = p.get("safe", 0) != 0 or self.state == SAFE_STOP

        # tap on the hat -> random twinkle (sketch reverts the scarf by itself afterwards)
        if p.get("taps", 0) > prev.get("taps", 0):
            self.taps_total += p["taps"] - prev.get("taps", 0)
            if not busy and not safe:
                # message first: the scarf twinkles for as long as the message takes to scroll by
                dur = self.try_call(self.hw.sign_text, S.TAP_TEXT, "med") or S.TWINKLE_S
                twinkle = max(S.TWINKLE_S, int(dur + 0.999))
                self.try_call(self.hw.scarf, "twinkle", ["all"], "fast", twinkle)
                self.sign_until, self.sign_idle = now + dur + 1, False
                self.set_state(REACTING, "tap on the hat")
                self.react_until = now + twinkle

        # visitors (events from the vision thread)
        while not self.world.events.empty():
            ev = self.world.events.get_nowait()
            if ev == "arrived":
                self.greet_pending = now         # greeted below, now or once we're free
            elif ev == "left":
                self.greet_pending = 0.0
                if not busy and not safe:
                    self.try_call(self.hw.scarf, "glow", ["all"], "slow", 0)
        if self.greet_pending:
            if now - self.greet_pending > S.GREET_LATE_S or not self.world.near:
                self.greet_pending = 0.0         # too late / they already walked off
            elif not busy and not safe and self.state != REACTING:
                self.greet_pending = 0.0
                self.greet(now)

        if self.state == REACTING and now > self.react_until:
            self.set_state(IDLE, "")
        if not busy and not safe and now > self.sign_until and not self.sign_idle:
            self.try_call(self.hw.sign_icon, "snowflake")
            self.sign_idle = True

        if self.debug == "imu":
            self.publish(S.DEBUG_TOPIC, json.dumps({"t": round(now, 3), **{k: p.get(k) for k in (
                "amag", "peak", "tilt", "yaw", "pitch", "roll", "taps")}}))
