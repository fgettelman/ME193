# Snow-Q ⛄ — an on-device LLM snowman on the Arduino UNO Q

Send Snow-Q a command over MQTT in plain English. A small LLM running **on the board** turns it into a
plan of skills; deterministic code checks the plan and runs it on the hardware. On its own, Snow-Q waves
and lights its scarf when someone walks up (camera + neural net), twinkles when you tap its hat (IMU),
and shuts everything off safely if it's knocked over.

```
laptop / instructor                     UNO Q  (Linux: Python app in App Lab container)
  MQTT ws://test.mosquitto.org:8080        mqtt_link ─► core.Snow ─► router ─┬─ fast path (regex)
  ME193/q/fiona/cmd  ───────────────────►                                   └─ llm.py ─► llama-server (native, :8085)
  replies on "fiona" ◄──────────────────   plan.validate ─► Executor ─► skills ─► hw.py ──Bridge RPC──┐
  heartbeat ME193/q/fiona/status           vision.py (webcam + MobileNet-SSD) ─► visitors           │
                                         MCU (STM32U585): sketch.ino ◄─────────────────────────────┘
                                           sign (matrix) · scarf LEDs · servo arm · MPU-6050 hat
                                           hard limits · watchdog · e-stop button · tip-over cutoff
```

## Wiring (pins used)

| Part | Board pin | Notes |
|---|---|---|
| Servo arm (vault-lock servo) | **D9** signal, **5V**, **GND** | 470–1000 µF capacitor across servo 5V/GND, close to the servo |
| Scarf LED 1 red | **D2** → 220 Ω → LED → GND | long leg (anode) to the resistor |
| Scarf LED 2 green | **D3** → 100 Ω → LED → GND | |
| Scarf LED 3 white | **D4** → 47 Ω → LED → GND | white/blue need ~3 V, so a small resistor |
| Scarf LED 4 blue | **D5** → 47 Ω → LED → GND | |
| Scarf LED 5 red | **D6** → 220 Ω → LED → GND | |
| Scarf LED 6 green | **D7** → 100 Ω → LED → GND | |
| Scarf LED 7 white | **D8** → 47 Ω → LED → GND | |
| Scarf LED 8 blue | **D10** → 47 Ω → LED → GND | |
| MPU-6050 in the hat | **Qwiic** cable, *or* VCC→**3.3V**, GND→**GND**, SDA→**SDA (D20)**, SCL→**SCL (D21)** | the sketch finds it on either (same as campus-nav) |
| E-stop pushbutton | **D12** ↔ **GND** | internal pull-up; press = safe state |
| USB webcam | USB-C port through a **USB-C hub with power pass-through** | the board's USB-C is also its power input |

```
                 UNO Q
           ┌──────────────────┐
  servo ───┤ D9   5V  GND     │── 470µF across 5V/GND
           │                  │
 LED1 red ─┤ D2 ─220Ω─►|─┐    │      ►| = LED, flat side/short leg to GND
 LED2 grn ─┤ D3 ─100Ω─►|─┤    │
 LED3 wht ─┤ D4 ─ 47Ω─►|─┤    │
 LED4 blu ─┤ D5 ─ 47Ω─►|─┤    │
 LED5 red ─┤ D6 ─220Ω─►|─┤    │
 LED6 grn ─┤ D7 ─100Ω─►|─┤    │
 LED7 wht ─┤ D8 ─ 47Ω─►|─┤    │
 LED8 blu ─┤ D10─ 47Ω─►|─┴─ GND
           │                  │
  button ──┤ D12 ──[ ]── GND  │
  hat IMU ─┤ Qwiic (or 3.3V/GND/SDA/SCL)
  webcam ──┤ USB-C hub ── power supply (5 V ≥ 3 A)
           └──────────────────┘
```

**Current budget.** LEDs: ≤ ~8 mA each from 3.3 V pins (well under the STM32's 20 mA per pin), and
the sketch caps brightness at 10/15 duty, so the scarf draws ≤ ~45 mA on average. Servo: a micro servo
draws ~150–250 mA moving and up to ~650 mA stalled from the board's 5 V. That's why the sketch limits
the arm's speed (150°/s) and why the capacitor is there. If the board resets when the arm moves, give the
servo its own 5 V supply (grounds connected). Use a 5 V ≥ 3 A USB-C supply for board + webcam + servo.

## Run it

All commands run from `final-project/` on the laptop. The laptop must be on **Tufts_Robot** Wi-Fi.

```bash
pip3 install paho-mqtt                       # laptop tools
python3 tests/test_core.py                   # 18 unit tests, no board needed
python3 deploy.py --models                   # once: person detector -> board (23 MB)
python3 deploy.py --setup-llm                # once: llama.cpp + Qwen2.5-0.5B on the board (+ --all for the comparison)
python3 deploy.py                            # upload + start the app (sketch compiles ~1 min)
python3 deploy.py --logs                     # watch it
python3 tools/send_cmd.py /status
python3 tools/send_cmd.py 'Type "Hi" on the LED matrix and then send back on MQTT on topic fiona message "I am done"'
python3 tools/send_cmd.py --listen           # see everything it says
python3 tools/camera_view.py                 # live camera + person boxes (over SSH; q closes)
```

If `models/` is empty (it's git-ignored): `curl -L -o models/deploy.prototxt https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/deploy.prototxt`
and `curl -L -o models/mobilenet_iter_73000.caffemodel https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/mobilenet_iter_73000.caffemodel`.

**MQTT commands** (topic `ME193/q/fiona/cmd`, replies on `fiona`):

| Command | What happens |
|---|---|
| `/status` | `RUNNING \| state=BUSY \| task="…" \| step 1/2 (sign_text) \| uptime …`. Answered right away, even while the LLM is thinking |
| `/stop` | cancels the plan, arm to rest, scarf off, sign `!` (the next command clears it) |
| `/test sign\|scarf\|arm\|imu\|cam\|all` | Stage 0 hardware checks, no LLM needed |
| `/bench` | Bridge RPC round-trip, n=50 |
| `/debug imu\|vision\|off` | streams sensor data to `ME193/q/fiona/debug` |
| `llm: <command>` | forces the LLM path (to show R4 works through the model) |
| anything else | LLM → plan → validator → executor |

## Test plan (do these in order; record results in MEASUREMENTS.md)

| Stage | Do | Pass when |
|---|---|---|
| 0 bring-up | `deploy.py --models`, `deploy.py`, then `send_cmd.py "/test all"`, `send_cmd.py /bench` | sign scrolls + 6 icons; LEDs 1–8 light in order then twinkle; arm 0/60/120, 150 clamped to 120, waves; IMU found on Qwiic with sane tilt; cam `ok` with fps > 1; RPC median recorded |
| 1 fixed command | `send_cmd.py --n 20 --gap 3 'Type "Hi" … "I am done"'`; `/status` during it; `/stop` | "Hi" on the matrix, reply `I am done` 20/20; median/p95 recorded |
| 2 model (no grammar) | `deploy.py --setup-llm --all`; for each model: `deploy.py --llm use <m>`, then `bench_llm.py --url http://10.247.137.90:8085 --grammar off --ssh arduino@10.247.137.90 --tag <m>-free` | table row per model; pick one |
| 3 grammar | same with `--grammar on` | parse/valid = 100 %; before/after table |
| 4 skills | `send_cmd.py "llm: write Hi on the LED matrix and then tell me over MQTT that it is done"`, "what is your yaw?", "wave your arm 3 times then say done", "how many visitors have you had?" | correct actions + replies with real values |
| 5 camera NN | `/debug vision` + `send_cmd.py --listen`; walk toward it, note the distance it triggers; leave it alone 1 h for false triggers; `/test cam` while `bench_llm.py` runs (fps with LLM) | trigger at ~1 m, 0–1 false triggers/hour |
| 6 snowman + IMU | `tools/imu_log.py` (20 taps + 20 bumps), `tools/imu_log.py --drift 300`, tip it over and time the alert | tap matrix ≥ 90 %, drift reported, tip-over → safe < 1 s |
| 7 demo | `deploy.py` (App Lab app restarts on boot), run the demo script below | everything in the CLAUDE.md checklist |

**Demo script (≈3 min):** `/status` → the instructor's "Type Hi" command → "llm: write Hi … tell me it's done" →
"what is your yaw?" (turn the snowman 90° first) → walk up (scarf fades on, sign says HI!, arm waves) → tap the hat
(random twinkle) → "how many visitors have you had?" → `/status` *while* sending "make the scarf blink red and green and
wave 3 times" → tip it over (alert on `fiona`) → stand it up → `/stop`.

## Files

| Path | What |
|---|---|
| `unoq_app/sketch/sketch.ino` | MCU: sign font/icons, scarf PWM + twinkle, servo clamp/slew, MPU-6050 filter + tap + tilt, watchdog, e-stop |
| `unoq_app/python/core.py` | state machine, command worker, skills, autonomous behaviors, /status |
| `unoq_app/python/plan.py` | skill table → validator, GBNF grammar, prompt text; executor with `{var}` result passing |
| `unoq_app/python/router.py` | /status, /stop, fast-path regex, `llm:` prefix |
| `unoq_app/python/llm.py` | prompt + llama-server client |
| `unoq_app/python/vision.py` | webcam + MobileNet-SSD person detector, "near" logic, visitor count |
| `unoq_app/python/hw.py` | Bridge wrapper (+ fake board for tests) |
| `unoq_app/python/settings.py` | every threshold and topic |
| `setup/llm.sh` | installs/starts llama.cpp on the board |
| `tools/` | `send_cmd.py`, `bench_llm.py`, `imu_log.py`, `laptop_sim.py` |
| `tests/` | `test_core.py` (unit), `commands.jsonl` (42 labelled commands) |
