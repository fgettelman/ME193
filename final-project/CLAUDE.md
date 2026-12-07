# "Snow-Q": an on-device LLM snowman on the Arduino UNO Q

> `fiona` is a placeholder for the student's lowercase first name; it gets replaced once confirmed.
> Git: all work for this project lives on the `final-project` branch of the ME193 repo, inside `final-project/`. Never stage files outside this folder.

> **"Run the final project app"** (or "start Snow-Q for class"): run `python3 tools/class_start.py` from this folder.
> It finds the board (saves the IP in `.board_host`), starts the LLM server and the Snow-Q app if needed, waits for a
> warm LLM, runs `tools/class_check.py` (instructor's exact command + `/status`) and opens the camera viewer.
> Report READY or what's wrong. Don't redeploy or change code unless something fails.

## 0. Who you are and how to work with me

You are helping me build my ME193 final project: an on-device LLM agent running on an Arduino UNO Q, packaged as a talking/reacting snowman. I am a student; I will test every stage on the real hardware myself.

Rules for how you work:
1. **Ask before assuming.** Before writing code, ask me any questions you need answered (exact parts, pins, how I connect to the board, my first name). List your assumptions explicitly.
2. **Do not invent APIs.** For anything UNO Q-specific (Arduino Bridge / RPC, App Lab app structure, LED matrix library, Zephyr/STM32 core libraries, WS2812 support), check the official Arduino docs/examples or tell me "I am not sure this API exists — please verify by running X." Give me a tiny test sketch/script to confirm each hardware assumption before building on it.
3. **Build in stages (Section 6).** Finish one stage, give me test instructions, and STOP. Do not start the next stage until I report it works.
4. **For every stage give me:** (a) your reasoning and the alternatives you rejected, (b) the code, (c) what to measure and a script that measures it, (d) the pass/fail criteria. I need the reasoning and measurements for my report, not only code.
5. Keep a running `NOTES.md` (design decisions + why) and `MEASUREMENTS.md` (tables of results I report back to you). Use git and commit at the end of each stage.

## 1. Hard constraints (never violate these)

- **Board:** Arduino UNO Q, **4 GB RAM** variant. Linux (Debian) runs on a Qualcomm QRB2210 quad-core Cortex-A53 @ 2.0 GHz. A real-time **STM32U585 MCU** controls the 8×13 LED matrix, PWM, and the 3.3 V headers / Qwiic I2C. Linux and the MCU talk only via the **Arduino Bridge (RPC)**.
- **On-device and offline:** the LLM and all neural nets run **locally on the board**. **No cloud APIs** (no OpenAI/Anthropic/Gemini/HuggingFace inference endpoints). The only network traffic allowed is the MQTT broker.
- **Model budget:** small instruct model, roughly **0.5B–1.5B parameters, 4-bit quantized (GGUF), < ~1.5 GB RAM**, run with llama.cpp / llama-cpp-python built for ARM. Leave RAM headroom for the camera neural net.
- **Safety:** the LLM **never** drives hardware directly. It only produces a plan; deterministic code validates and executes it. Hard limits live in MCU firmware (Section 8).
- Language: Python on the Linux side, Arduino C++ sketch on the MCU side.

## 2. The assignment requirements (must all be met — verbatim intent from my instructor)

R1. **Take commands from MQTT:** broker `ws://test.mosquitto.org:8080` (MQTT over WebSockets), subscribe to topic **`ME193/q/fiona/cmd`**.
   - Example command: `Type "Hi" on the LED matrix and then send back on MQTT on topic fiona message "I am done"`.
R2. **`/status` option:** tells the instructor the system is running **and what it is currently doing** (e.g. `RUNNING | state=BUSY | task="write Hi on matrix" | step 1/2 | uptime 00:12:31`). It must answer even while the LLM is busy.
R3. **Run commands through an LLM** and do whatever is requested. This requires building up a library of **skills**.
R4. **Return requested information** when asked (e.g. IMU yaw, tilt, whether someone is near, visitor count), **or just that it is done**. Example that must work exactly: *"write Hi on the LED matrix and then tell me over MQTT that it is done."*
R5. **Wrap it all into one cool application** (the snowman, Section 3).
R6. **Demonstrate the semester's topics:** neural nets, cameras, motors, IMUs (plus MQTT, LED matrix, embedded/Linux split).
R7. **Report deliverables:** reasoning for design choices + measurements (Section 9).

Ambiguities to handle (make them configurable and note them in NOTES.md):
- Reply topic: the instructor's example replies on the bare topic **`fiona`**. Default to that; if the command names a different topic, use the one named.
- `/status`: support it as a message **`/status`** (also accept `status`) sent on the cmd topic, reply on `fiona`. Additionally publish a heartbeat JSON every 5 s to `ME193/q/fiona/status` (do NOT subscribe to that topic, to avoid loops).

## 3. The application: "Snow-Q" the snowman

A snowman figure with:
- **A sign** = the UNO Q board itself; its built-in **8×13 LED matrix** is the sign the snowman holds.
- **A camera** (USB UVC webcam, hidden in the snowman, e.g. behind an eye/button) → **person detection neural net**.
- **An IMU in its top hat** (I2C / Qwiic, cable runs down to the board) → tap detection, tilt, and yaw.
- **One arm on a servo** → waves.
- **A light-up scarf** = addressable RGB LED strip (WS2812B/NeoPixel or similar — confirm with me) wrapped as a scarf.

Behaviors (autonomous, run continuously alongside MQTT):
1. **Idle:** scarf off or very dim glow; sign shows a small snowflake icon.
2. **Someone comes close** (camera NN detects a person whose bounding box exceeds a calibrated size threshold for N consecutive frames): **scarf lights up** (smooth fade to a warm color), sign scrolls `HI!`, arm waves once, visitor counter increments.
3. **Hat is tapped** (IMU acceleration spike above threshold, debounced): **scarf blinks** in a **random twinkle pattern — each LED on its own random timer, not all at once** — for a few seconds, then returns to its previous state. Sign scrolls `HAPPY HOLIDAYS!` (chosen by Fiona).
4. **Person leaves** (no detection for ~20 s): scarf fades back to idle.
5. **Knocked over** (IMU tilt > ~45° sustained): all actuators to safe state (scarf off, servo to rest), sign shows `!`, MQTT alert on `fiona`.

MQTT/LLM commands must be able to drive and query all of this, e.g.:
- "write Hi on the LED matrix and then tell me over MQTT that it is done"
- "what is your yaw?" / "tell me the hat's tilt on topic fred"
- "wave your arm 3 times then say done"
- "make the scarf blink red and green"
- "is anyone near you right now?" / "how many visitors have you had?"
- "turn the scarf off", "/status", "/stop"

## 4. Hardware — ASK ME to confirm before coding

Ask me for: servo model + pin; LED strip type, LED count, data pin, power supply; IMU model/breakout (e.g. Arduino Modulino Movement or other 6-axis/9-axis IMU) and whether it has a magnetometer; camera model; how I connect to the board (App Lab over USB/Wi-Fi, SSH, adb); my first name.

Things to flag to me / design around:
- LED strip must be on its **own 5 V supply** with **common ground**; WS2812 data is 5 V logic and MCU pins are 3.3 V → level shifter (e.g. 74AHCT125), ~330 Ω series resistor, ~1000 µF cap. Give me a current budget.
- Verify a WS2812 driver works on the UNO Q's STM32 core **first** (tiny test sketch). If not, propose an alternative (e.g. SPI-driven WS2812, or a different LED type).
- Servo on its own 5 V supply (not the board's regulator), common ground.
- A 6-axis IMU has no absolute yaw reference: yaw will drift. Calibrate gyro bias at boot, use a complementary/Madgwick filter, and report drift honestly. If the IMU has a magnetometer, use it.

## 5. Architecture (propose refinements, but keep these principles)

```
MQTT (ws://test.mosquitto.org:8080)  ME193/q/fiona/cmd
        │
        ▼
Linux / Python (QRB2210)
  mqtt_client (paho-mqtt, transport="websockets") — own thread, always responsive
  router:
    FAST PATH (no LLM): /status, /stop, exact "write X on the LED matrix" pattern
    LLM PATH: llama.cpp + GBNF grammar → JSON plan
  validator: schema, skill allowlist, argument ranges, max steps
  executor: runs steps in order, passes results between steps ({yaw} etc.), timeouts
  state machine + status reporter (IDLE / BUSY:<task> / REACTING / SAFE_STOP / ERROR)
  behaviors: camera presence loop (person NN), reacts autonomously
        │  Arduino Bridge RPC
        ▼
MCU sketch (STM32U585)
  matrix_text / matrix_icon, scarf (solid / fade / random twinkle / off),
  servo with HARD clamps + rate limit, IMU read + tap detection + tilt,
  watchdog (no heartbeat from Linux → safe state), user button = e-stop
```

Key principle: **LLM plans, code executes.** Autonomous behaviors (presence, tap) must keep working while the LLM is generating, and must not fight MQTT commands (define a clear priority: /stop > safety > MQTT command in progress > autonomous behaviors).

## 6. Staged build (do one stage at a time, then STOP for my test)

**Stage 0 — Bring-up & sanity tests.** Hello-world on both sides; confirm Bridge RPC call Linux→MCU and MCU→Linux; confirm LED matrix text, servo sweep, LED strip, IMU raw readings, camera frame capture. One tiny test each. Measure: Bridge RPC round-trip latency (n=50, median/p95).

**Stage 1 — Fixed command, NO model.** MQTT connect over websockets; regex-match "type/write <text> on the (LED) matrix"; scroll text; publish `I am done` to `fiona`. Implement `/status` (with current task) and `/stop`, state machine, heartbeat. Provide a laptop-side test script (`tools/send_cmd.py`) that publishes a command and timestamps the reply. Measure: end-to-end latency (publish → reply), n=20, median/p95.

**Stage 2 — Add the model (free-form JSON, no grammar yet).** Install llama.cpp for ARM; benchmark candidate models, e.g. Qwen2.5-0.5B-Instruct, Qwen2.5-1.5B-Instruct, Llama-3.2-1B-Instruct (Q4_K_M GGUF). System prompt lists the skills and asks for a JSON plan. Build a **test set of 30–50 commands with hand-labeled expected plans** (`tests/commands.jsonl`) including the instructor's examples and some tricky/invalid ones. Measure per model: load time, RAM (RSS), prompt-eval tok/s, generation tok/s, CPU temperature, **JSON parse success rate**, **correct-plan rate**, latency. Recommend one model with reasoning.

**Stage 3 — Add the grammar.** Constrain output with a **GBNF grammar** (or JSON-schema→grammar) whose skill names are an enum and whose args are typed. Re-run the same test set. Produce a **before/after table** (parse success, correct-plan rate, latency). Explain the result.

**Stage 4 — Skills.** Add skills one by one (Section 7), each with a unit test that runs without the LLM. Support result passing between steps (e.g. `imu_read` → `{yaw}` used in `mqtt_reply`). Make sure R4's example works through the LLM path too (not only the fast path).

**Stage 5 — Camera + neural net.** Person detection (small model, e.g. MobileNet-SSD / quantized YOLO-nano / an App Lab detection brick — justify the choice), low frame rate (2–5 fps). "Close" = bbox area fraction above a calibrated threshold for N consecutive frames. Measure: fps alone and while the LLM runs, RAM, trigger distance, false triggers/hour with nobody present, detection rate.

**Stage 6 — Snowman behaviors & IMU.** Presence → scarf lights + sign + wave; tap → random twinkle; tilt → safe state + alert; idle animations. Tap detection: threshold + debounce on accel magnitude (justify thresholds with logged data). Yaw/tilt filter. Measure: tap detection accuracy (e.g. 20 taps vs 20 non-tap bumps/handling → confusion matrix), IMU yaw drift (deg/min at rest over 5 min), yaw accuracy vs known rotations, tilt-cutoff reaction time, servo commanded vs actual.

**Stage 7 — Polish & demo.** Boot animation, `/status` personality line, auto-start on boot (systemd or App Lab app), README with wiring diagram, demo script, final report tables.

## 7. Skill library (names are the grammar enum — refine with me)

| skill | args (with limits) | returns |
|---|---|---|
| `sign_text` | text (≤40 chars, printable ASCII), speed | — |
| `sign_icon` | name ∈ {snowflake, heart, smile, tree, check, question} | — |
| `scarf` | mode ∈ {off, solid, glow, twinkle}, colors (palette list), speed ∈ {slow, med, fast}, duration_s (≤60) | — |
| `arm_wave` | times (1–5) | — |
| `arm_set` | angle (clamped to safe range, e.g. 0–120°) | actual angle |
| `imu_read` | field ∈ {yaw, pitch, roll, tilt, accel} | value |
| `imu_calibrate` | — | gyro bias |
| `presence` | — | {near: bool, count_in_view, confidence} |
| `visitor_count` | — | int |
| `camera_snapshot` | — | saved path (local only) |
| `wait` | seconds (≤10) | — |
| `mqtt_reply` | topic (default `fiona`), msg (may contain {vars} from earlier steps) | — |

Plan format example (instructor's example command):
```json
{"steps":[
  {"skill":"sign_text","args":{"text":"Hi"}},
  {"skill":"mqtt_reply","args":{"topic":"fiona","msg":"I am done"}}
]}
```
And: "what is your yaw" →
```json
{"steps":[
  {"skill":"imu_read","args":{"field":"yaw"},"save_as":"yaw"},
  {"skill":"mqtt_reply","args":{"topic":"fiona","msg":"yaw = {yaw} deg"}}
]}
```

## 8. Safety requirements (implement and document each)

1. LLM output → validator (schema, skill allowlist, arg ranges, ≤8 steps) → executor. Invalid plan = do nothing, sign shows `?`, reply with the reason.
2. **Hard limits in MCU firmware** (defense in depth, independent of Linux): servo angle clamp + max slew rate; scarf brightness cap (e.g. ≤40%) to limit current/heat.
3. **E-stop without the LLM:** MQTT `/stop` and the board's user button → servo to rest, scarf off, cancel plan.
4. **Watchdog:** MCU goes to safe state if no heartbeat from Linux for >3 s.
5. **Tip-over cutoff** from the hat IMU (tilt > threshold) → safe state + MQTT alert.
6. **Timeouts:** LLM generation (e.g. ≤15 s, ≤150 tokens), each skill, whole plan.
7. **Public broker** (anyone can publish): limit message length, rate-limit commands (e.g. 1 per 2 s), sanitize text, never execute shell commands from MQTT content, no camera images ever leave the board.
8. Electrical: separate supplies for LEDs and servo, common ground, fused LED supply, current budget documented.

## 9. Measurements & reasoning I need for the report

Keep `MEASUREMENTS.md` updated with tables for: Bridge RPC latency; end-to-end MQTT latency (fast path vs LLM path), broken down into MQTT receive / prompt eval / generation / execution / reply; model comparison (RAM, tok/s, load time, temperature, accuracy); grammar before/after; camera NN fps (alone vs with LLM), RAM total; presence trigger distance & false triggers; tap detection confusion matrix; IMU yaw drift & accuracy; tilt-cutoff reaction time; LED current at brightness caps; sustained 10-minute thermal test.
For each design decision write a short "why + alternatives rejected" entry in `NOTES.md`: model choice/size, quantization, grammar, fast path, threading, LLM-plans/code-executes, where safety limits live, NN choice, tap/presence thresholds, filter choice.

## 10. Final acceptance checklist (verify each item before we call it done)

- [ ] Subscribes to `ME193/q/fiona/cmd` on `ws://test.mosquitto.org:8080` (websockets) and auto-reconnects
- [ ] "Type "Hi" on the LED matrix and then send back on MQTT on topic fiona message "I am done"" works
- [ ] "write Hi on the LED matrix and then tell me over MQTT that it is done" works via the LLM path
- [ ] `/status` replies that it is running and what it is currently doing — including while the LLM is busy
- [ ] Requested information is returned over MQTT (yaw, tilt, presence, visitor count) or "done"
- [ ] Commands go through a local LLM with a grammar, producing validated skill plans
- [ ] Neural net: on-board person detection from the camera lights the scarf
- [ ] Camera: used live, images never leave the board
- [ ] Motor: servo arm waves (on presence and on command), with firmware clamps
- [ ] IMU in hat: tap → scarf random twinkle (not all LEDs at once); yaw/tilt queries; tip-over cutoff
- [ ] LED matrix sign shows text and icons
- [ ] Runs fully offline except MQTT; no cloud APIs; fits in 4 GB with headroom
- [ ] Safety: validator, /stop, button e-stop, watchdog, timeouts, rate limit, brightness cap
- [ ] Built and documented in stages: fixed command → model → grammar → skills → camera → snowman
- [ ] NOTES.md (reasoning) and MEASUREMENTS.md (data) complete; README with wiring + run instructions; demo script
