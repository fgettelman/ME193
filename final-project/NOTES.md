# Design notes: why each choice, and what was rejected

## Architecture: LLM plans, code executes
The LLM's only output is a JSON plan. `plan.validate()` checks it against one table (`plan.SKILLS`):
skill allowlist, argument types, ranges, ≤ 8 steps, reply topic not the command topic or a wildcard. Only
then does the executor call skills. The same table generates the GBNF grammar and the skill list in the
prompt, so the three can't drift apart. *Rejected:* letting the model call tools freely, or emit code. A
0.5B model hallucinates, and anyone can publish to a public broker, so nothing it says may reach
hardware unchecked.

## Where safety limits live: in the MCU firmware
The servo clamp (0–120°), slew limit (150°/s), LED brightness cap, watchdog, e-stop button and tip-over
cutoff are all in `sketch.ino`. They hold even if Python crashes or sends nonsense. Python also validates
(defense in depth). *Rejected:* limits only in Python, because a Python bug would remove them.

## Linux ↔ MCU interface: one-int RPC functions
Every Bridge function takes one `int` (or nothing) and returns an `int` or `String`. That is exactly what
vault-lock and campus-nav proved on this board. Text goes over as 4 ASCII chars packed per int, and scarf
commands pack mode/speed/mask/duration into one int. *Rejected:* String/multi-argument RPC calls, which
are unverified on the UNO Q (CLAUDE.md rule 2). One `poll()` call at 10 Hz returns all sensor state *and*
is the watchdog heartbeat. *Rejected:* MCU→Linux notifications, since a 10 Hz poll gives ≤ 100 ms latency,
which is fine for taps and tilt, and is simpler and proven.

## Fast path
A regex handles the instructor's exact command shape ("type/write X on the (LED) matrix [and then send …
topic T message "M"]") with no model: about 0.7 s instead of several seconds, and it can't misparse. If
anything else follows (wave, yaw, …) it goes to the LLM. `llm: …` forces the LLM path, so R4 is shown
through the model too. Configurable: `FAST_PATH` in settings.

## Threading
paho's network thread answers `/status`, `/stop`, `/test`, `/bench` directly, never waiting on the LLM. One
worker thread runs commands one at a time; the queue holds 2 more and then replies "busy". A 10 Hz tick
thread polls the MCU and runs behaviors. The vision thread runs the camera. The LLM itself is a separate
process (llama-server), so a 10 s generation can't stall anything else. Priority: `/stop` & button >
tip-over > MQTT command in progress > autonomous behaviors (behaviors skip while a plan runs or while in
safe state).

## LLM runtime: llama-server native on the board, not in the app container
App Lab apps run in a container that is rebuilt from `requirements.txt`, and compiling llama-cpp-python
there would be slow and fragile. llama-server (prebuilt llama.cpp b12930, ubuntu-arm64 CPU build, with a
build-from-source fallback) runs natively and keeps the model loaded and its prompt cache warm across app
restarts. The app finds it at 127.0.0.1 / the container gateway on port 8085. It binds 0.0.0.0 so the
container and the laptop benchmark can reach it. That means anyone on Tufts_Robot could query it; it
can't control hardware, so this is accepted and noted.

## Model choice: Qwen2.5-0.5B, confirmed by the Stage 2 table
Candidates: Qwen2.5-0.5B-Instruct, Llama-3.2-1B-Instruct, Qwen2.5-1.5B-Instruct, all Q4_K_M GGUF
(0.49 / 0.81 / 1.12 GB files). Default: **Qwen2.5-0.5B**. It is the fastest on 4×A53 cores and smallest in
RAM, leaving room for the camera net. Its weakness, malformed or invented JSON, is what the grammar fixes.
Switch to 1.5B only if the grammar run's correct-plan rate is much lower and its latency is acceptable.
**Measured (MEASUREMENTS.md):** with the grammar, 0.5B: 45 % correct, 4.5 s median, no timeouts. 1.5B: 64 %
correct but 11.6 s median, 6/42 over 15 s, 2 timeouts (one was R4). Llama-3.2-1B: 33 %, 10.9 s. Most of
1.5B's extra correct answers are differences the executor already covers, so 0.5B stays.
**Quantization:** Q4_K_M is the usual quality/size sweet spot. Q8 would double RAM and halve speed;
Q2/Q3 lose too much accuracy at this size.

## Grammar (Stage 3)
GBNF generated from the skill table: each skill is its own rule with its exact argument names, enums
(colors, icons, fields, speeds), small integer ranges as alternatives (e.g. `times` ∈ 1–5), and strings
limited to printable characters and max length. The model physically cannot produce an unknown skill, a
wrong argument name, or "purple". Expected: parse and valid rate → 100 %. Correctness only improves where
errors were format errors, not where the model misread the user (that shows in the before/after table).
Temperature 0 for repeatable plans. 160-token cap.

## Prompt
A short skill list (generated), 5 rules, 4 examples (the instructor's command, a query with `{var}` and a
custom topic, a two-step action, a refusal). The system prompt is identical every time, so llama-server's
prompt cache means only the user's words are evaluated after the first call. The app warms the cache at
startup.

## Result passing
Each skill result is saved under a default name (`yaw`, `tilt`, `near`, `visitors`, `angle`, …) or
`save_as`, and `mqtt_reply` fills `{name}`. Default names exist because small models often forget `save_as`.
If a plan has no reply step, the executor sends "I am done" (R4: "or just that it is done").

## Person detector: MobileNet-SSD (Caffe) through OpenCV dnn
A real CNN detector with a person class, 23 MB. It needs only OpenCV, which is already in the container
(vault-lock used cv2 there), at 300×300 input and 3 fps. *Rejected:* YOLO-nano (needs onnxruntime or
ultralytics in the container), HOG (not a neural net), App Lab detection brick (unverified here). 3 fps on
2 OpenCV threads leaves 2+ cores for the LLM. "Near" = biggest person box ≥ 12 % of the frame (calibrate in
Stage 5) for 3 frames in a row. "Left" = no person at all for 5 s (`LEAVE_S`; first 20 s, shortened so the wave can be re-triggered quickly in a demo), so someone standing still doesn't count
as a new visitor. Frames never go over MQTT or the internet; `camera_snapshot` saves locally, keeps 5. For setup and
the demo, `tools/camera_view.py` shows the live camera with the detector's boxes on the owner's laptop.
Frames go over SSH (encrypted, only the owner's key) and are only written while the viewer keeps a flag
file fresh. They stop 10 s after the window closes. *Rejected:* an HTTP stream (anyone on Tufts_Robot
could watch) and MQTT (public broker).

## IMU: MPU-6050 in the hat, filtered on the MCU
200 Hz, ±8 g, ±1000°/s, DLPF 184 Hz (keeps the short tap spike). At boot it holds still 2 s for the gyro
bias and the "up" direction, and retries if it moved. **Tilt:** complementary filter on the gravity vector
(gyro rotation + 2 % pull toward the accelerometer when |a| ≈ 1 g); tilt = angle from the boot "up", so the
IMU can be mounted at any angle in the hat. **Yaw:** gyro rate about the current vertical, integrated. The
MPU-6050 has no magnetometer, so yaw drifts; it is reported honestly (Stage 6 drift test), and
`imu_calibrate` re-zeros it. *Rejected:* Madgwick (more code, and without a magnetometer it doesn't stop yaw
drift either). **Tap:** |a|−1 g above 0.6 g that drops back within 80 ms, 400 ms refractory. The duration
test separates sharp taps from handling or carrying, which are longer. Thresholds to be set from
`imu_log.py` data. **Tip-over:** tilt > 45° for 0.5 s → safe state latched until upright (< 30°) for 2 s.

## Scarf: 8 plain LEDs on pins, software PWM
The student chose plain LEDs: guaranteed to work from 3.3 V pins, no 5 V level shifting, no unverified
WS2812 driver. Each LED has a fixed color (red, green, white, blue ×2), so "blink red and green" lights
those LEDs. 16-level software PWM gives fades and glow. It first ran in `loop()` at 250 Hz, but IMU reads, Bridge RPCs and the servo interrupt held the loop up, which stretched on/off phases into visible flicker. It now runs from a Zephyr `k_timer` interrupt every 200 µs (312 Hz), independent of `loop()`. *Rejected:* hardware PWM (only some pins support it, unverified on the UNO Q). **Twinkle:** each LED has
its own random timer (50–900 ms depending on speed), so they never blink together. A tap twinkle is a
timed overlay; the sketch restores the previous scarf state by itself.

## CPU sharing: the detector pauses while the LLM thinks
Measured on the board: with the person detector (onnxruntime) running beside llama.cpp, generation
fell from 8.8 to 1.5 tok/s and an LLM command took 27 s instead of 6.6 s. llama.cpp keeps 4 threads
spinning in lockstep, so one busy core stalls all of them. *Chosen:* the vision thread pauses while a plan
is generated (~4-5 s per command). Presence misses a few frames, which doesn't matter for "someone walked
up". *Rejected:* fewer llama threads (slower all the time) and pinning cores (more setup, smaller gain).

## Public-broker hardening
300-character limit, 1 command per 2 s, 2 queued at most, text limited to printable ASCII ≤ 40 characters
for the sign, reply topics validated (no `#`/`+`, not our cmd topic), no shell or eval anywhere, no images
over MQTT. We never subscribe to our own status topic (no loops).

## Ambiguities resolved
- Reply topic: bare `fiona` (instructor's example), or whatever topic the command names.
- `/status` and `status` both work, on the cmd topic; reply on `fiona`. Heartbeat JSON every 5 s on
  `ME193/q/fiona/status`.
- WebSockets path `/` on test.mosquitto.org:8080 (verified from the laptop: connected and round-tripped).

## Servo twitch: pulses only while moving
On the UNO Q the Servo library makes each pulse by toggling D9 from a timer interrupt every 4 µs. Other
interrupts (IMU I2C at 200 Hz, Bridge serial) delay it, so the pulse width wobbles and the servo
twitches while holding still. *Chosen:* the sketch sends pulses only while the arm moves and detaches
500 ms after it arrives. It forces D9 LOW after detaching, since detach can leave the pin HIGH. A light
arm holds its place unpowered. Safe stops still drive the arm back to rest. *Rejected:* filtering in
Python (the jitter comes from the MCU) and hardware PWM on D9 (its frequency on this core is not
confirmed to be 50 Hz).

## Safety net for dropped sign steps (code, not prompt)
The 0.5B model often leaves out "write X on the matrix" when it comes second in a command. Prompt fixes
were measured and rejected (MEASUREMENTS.md): a two-part example was copied too literally (36 % vs 45 %),
and a rule alone changed nothing. *Chosen:* `plan.ensure_sign_text()` finds "write/type/say/scroll/spell X
on the matrix/sign/screen/display" in the user's command and inserts the sign step if the plan has none,
where the user put it. Icons ("put a tree on the matrix") are left to the model. Two-part commands
reaching the sign: 3/8 -> 7/8. *Also:* commands sent during the ~1 min LLM warm-up after start now wait
for it (with a "still warming up" reply) instead of timing out.
