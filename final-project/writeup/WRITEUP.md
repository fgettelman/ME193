# Snow-Q: an on-device LLM snowman on the Arduino UNO Q

**Fiona Gettelman · ME193 final project · December 2026**

**GitHub:** [github.com/fgettelman/ME193/tree/final-project/final-project](https://github.com/fgettelman/ME193/tree/final-project/final-project) (branch `final-project`)

**Movies:** 1-minute system overview (stop-motion, no voice-over) · 3-minute transformer explainer (stop-motion, voice-over). Their scripts are in the appendix.

## Introduction

Snow-Q is a 10-inch snowman that you control by sending it plain English over MQTT. A small language
model (Qwen2.5-0.5B) runs **on the Arduino UNO Q itself, with no cloud AI**. It turns a command like
"wave twice and tell me your tilt" into a step-by-step plan, and ordinary code checks that plan
before anything moves.

The snowman also acts on its own:
- A webcam and a person-detection neural net make it wave and light its scarf when someone walks up.
- An IMU in its top hat makes it twinkle and scroll "HAPPY HOLIDAYS!" when you tap the hat, and
  shuts everything off safely if it gets knocked over.
- The UNO Q's LED matrix is the sign the snowman holds.

The project ties together the semester's topics: neural nets, cameras, motors, IMUs, MQTT, the
Linux/microcontroller split, and a transformer LLM.

**The assignment test works exactly as written.** Snow-Q listens on
`ws://test.mosquitto.org:8080`, topic `ME193/q/fiona/cmd`:
- `Type "Hi" on the LED matrix and then send back on MQTT on topic fiona message "I am done"`
  scrolls "Hi" and replies `I am done` on topic `fiona` in about 1.7 s.
- `/status` answers in under 0.2 s, even while Snow-Q is busy, with what it is doing. For example:
  `RUNNING | state=BUSY | task="Type "Hi" on the LED matrix…" | step 1/2 (sign_text) | uptime 00:03:20 | llm=ok qwen2.5-0.5b | cam=ok 2.3fps | …`.

## How the system works

![Snow-Q architecture](arch)

1. **MQTT in.** A Python app on the board's Linux side (Debian on the Qualcomm QRB2210) subscribes to
   the command topic over WebSockets. The MQTT thread never waits on the LLM, so `/status` and
   `/stop` always answer immediately.
2. **Router.** `/status`, `/stop` and the exact "Type X on the LED matrix…" command take a **fast
   path** (a regular expression, no LLM). Everything else goes to the LLM.
3. **LLM plans.** llama.cpp runs Qwen2.5-0.5B-Instruct (4-bit) as a local server. A **GBNF grammar**
   forces its output to be a JSON plan using only Snow-Q's 12 skills.
4. **Code checks.** A validator checks every step: the skill exists, the argument types and ranges
   are right (arm 0–120°), there are at most 8 steps, and the reply topic is safe. An invalid plan
   does nothing, shows `?` on the sign, and replies with the reason.
5. **Code executes.** An executor runs the steps in order and passes results between them (e.g. a
   reading saved as `{tilt}` is inserted into the reply).
6. **Bridge RPC to the microcontroller.** The STM32U585 runs the sign, the scarf LEDs, the servo and
   the MPU-6050. Its firmware enforces its own limits:
   - servo clamped to 0–120° and at most 150°/s
   - LED brightness cap
   - watchdog: safe state after 3 s without contact from Linux
   - e-stop button
   - tip-over cutoff above 45°.
7. **Behaviors run in parallel.** A camera thread runs an SSD-MobileNet person detector (about 2.3
   fps). A 10 Hz loop polls the IMU, reacts to taps and tip-overs, and greets visitors.

**The 12 skills:**
| Skill | Arguments | Returns |
|---|---|---|
| `sign_text` | text ≤ 40 chars, speed slow/med/fast | — |
| `sign_icon` | snowflake / heart / smile / tree / check / question | — |
| `scarf` | mode off/solid/glow/twinkle, colors blue/green/white/all, speed, duration 0–60 s | — |
| `arm_wave` | times 1–5 | — |
| `arm_set` | angle 0–120° | `{angle}` |
| `imu_read` | yaw / pitch / roll / tilt / accel | `{yaw}` … |
| `imu_calibrate` | — | `{bias}` |
| `presence` | — (camera neural net) | `{near}` |
| `visitor_count` | — | `{visitors}` |
| `camera_snapshot` | — (saved on the board, never sent) | `{path}` |
| `wait` | 1–10 s | — |
| `mqtt_reply` | topic, msg ≤ 120 chars with `{name}` | — |

## Model comparison: why Qwen2.5-0.5B

Claude and I benchmarked three small instruct models, all 4-bit (Q4_K_M) GGUF files, with llama.cpp
on the board. Each ran a hand-labelled test set of 42 commands: the instructor's examples, queries,
multi-step actions, and 7 impossible or unsafe commands that should be refused. "Correct" is strict:
the same skills in the same order with the right key arguments.

| Model | RAM | Speed | Valid plan | Correct plan | Median time | Over 15 s | Timeouts |
|---|---|---|---|---|---|---|---|
| **Qwen2.5-0.5B (chosen)** | 630 MB | 8.8 tok/s | 95 % | 45 % | **4.5 s** | 0 / 42 | **0** |
| Llama-3.2-1B | 1011 MB | 3.0 tok/s | 95 % | 33 % | 10.9 s | — | 1 |
| Qwen2.5-1.5B | 1289 MB | 3.0 tok/s | 93 % | **64 %** | 11.6 s | 6 / 42 | 2 |

*All three with the grammar on. Without the grammar, valid plans were 67 % / 21 % / 86 %.*

**Why we chose Qwen2.5-0.5B:**
- Qwen 1.5B understands commands best. But it is 2.6× slower, 6 of 42 commands took over 15 s, and
  2 hit the 30 s timeout, one of them the instructor's own R4 example.
- When we looked at the 12 commands only 1.5B got right, 8 were harmless differences that our
  executor already covers, such as an extra "I am done" reply. Only 4 were real wins.
- Llama-3.2-1B was worse than the small Qwen at both accuracy and speed.
- For a demo, a snowman that answers in about 5 s and never times out beats one that is more
  accurate but often takes 15–20 s.
- The 0.5B model also uses half the RAM, which leaves room for the camera neural net.

**The grammar mattered as much as the model.** With Qwen 0.5B, adding the GBNF grammar raised:
- JSON parse success from 88 % to **100 %**
- valid plans from 67 % to **95 %**
- strictly correct plans from 36 % to **45 %**

It costs about 0.4 s. The grammar fixes format; it cannot fix misunderstanding.

**Fixing a weakness with code, not prompts.** The 0.5B model often drops "write X on the matrix" when
it comes second in a command. We measured three prompt and grammar fixes, and each one was neutral or
made the 42-command score worse. For example, a new prompt example dropped it from 45 % to 36 %,
because the model copied the example too literally. So I kept the prompt and added a deterministic
check: if the command says "write X on the matrix" and the plan has no sign step, code adds one.
That raised two-part commands from 3/8 to 7/8 reaching the sign.

## Key measurements

| What | Result |
|---|---|
| Bridge RPC round trip, Linux ↔ MCU (n = 50) | median 5.7 ms, p95 6.1 ms |
| Instructor command, fast path, publish → "I am done" (n = 20) | median 1.74 s, p95 2.20 s (includes 1.5 s showing "Hi") |
| `/status` reply, including while busy | 0.17–0.28 s |
| LLM command end to end (n = 5) | median 6.6 s, p95 8.3 s: 0.3 s prompt + 4.6 s generation (8.3 tok/s) + 1.5 s execution |
| LLM command with the camera net running at the same time | 27.3 s (1.5 tok/s), so the detector now pauses while the LLM thinks |
| Person detector (SSD-MobileNet-v1, ONNX) | 364 ms per frame, 2.3 fps in use |
| RAM | llama-server about 630 MB; board total about 1.1 GB of 3.7 GB |
| CPU temperature during the benchmark | 41 → 62 °C |
| Cold start (power on → app running) | 52 s; LLM warm-up 6–49 s more (commands sent during warm-up now wait instead of failing) |

## Successes

- **Fully on-device.** The LLM, the person detector and all control run on the UNO Q. The only
  network traffic is MQTT.
- **The assignment's exact test passes**: 4/4 automated checks, including `/status` while busy and a
  reply on a different topic. It also tolerates curly quotes, lowercase and missing quotes.
- **A real comparison** of three models and of grammar vs. no grammar, on 42 labelled commands.
- **LLM plans, code executes.** A model mistake can't move the arm past 120° or run anything that
  isn't a skill. Out-of-range requests like "move your arm to 300°" get an explained refusal.
- **Autonomous behaviors work**: the camera neural net makes it wave at visitors, a hat tap makes it
  twinkle and scroll "HAPPY HOLIDAYS!", and tipping it over triggers a safe stop with an MQTT alert.
- **Hardware problems solved in software**:
  - **Servo twitch:** pulses are now sent only while the arm moves.
  - **LED flicker:** the LED dimming now runs from a timer interrupt.
  - **CPU fight between the LLM and the camera:** the detector pauses while the LLM thinks.
- **Starts by itself** after power-on, and `tools/class_start.py` gets everything ready with one
  command.

## Limitations

- **Accuracy:** the 0.5B model gets only 45 % of plans strictly right. It sometimes picks the wrong
  skill (a "christmas tree" request moved the arm), drops steps, and acted on 5 of 7 commands that
  should have been refused. The validator and firmware limits keep those mistakes safe, but not
  always correct.
- **Speed:** LLM commands take 4–7 s, plus up to about 1 minute of warm-up after a restart. Only the
  fast-path commands are near-instant.
- **Shared CPU:** the camera net pauses while the LLM thinks, so presence detection is briefly blind
  during a command.
- **Yaw drifts:** the MPU-6050 has no magnetometer, so yaw is integrated from the gyro and slowly
  wanders. `imu_calibrate` re-zeros it.
- **Power:** the servo runs from the board's 5 V. On laptop USB power it can twitch or reset the
  board. Arm pulses stop when it is still, so the arm isn't actively held in place.
- **Simple hardware:** 5 plain LEDs (blue, white, green, no red) instead of an RGB strip.
- **"Near" is approximate:** it means a person's box covers at least 12 % of the frame. It is not a
  measured distance.
- **Public broker:** anyone can publish to the topic. Commands are rate-limited (1 per 2 s),
  length-limited and validated, but there is no authentication.
- **Not yet measured:** tap-detection confusion matrix, yaw drift, presence trigger distance and
  false triggers, tilt reaction time, and a 10-minute thermal test.

## What I would do next

1. **Fine-tune the 0.5B model** (e.g. LoRA) on a few hundred generated Snow-Q commands and plans.
   That should raise accuracy toward the 1.5B model's without losing the 0.5B's speed.
2. **Remove the warm-up:** save llama.cpp's prompt cache to disk, so a reboot doesn't need about a
   minute to re-read the system prompt.
3. **Better hardware:**
   - a separate 5 V supply for the servo
   - an addressable RGB LED strip with a level shifter for a real scarf
   - a 9-axis IMU with a magnetometer, so yaw doesn't drift.
4. **Smarter presence:** track people across frames, and calibrate the box size against measured
   distance.
5. **Security:** a private broker or signed commands, so only I and the instructor can control it.
6. **Finish the measurements** listed above, and add voice input with a microphone and an on-board
   speech model.

## Reflection questions

*Draft answers: edit them into your own words, and swap in your instructor's exact questions if
they differ.*

**What did you learn?**
I learned how a transformer turns text into a plan one token at a time. I also learned that a small
model on a small board can be useful if you constrain it: the grammar took valid plans from 67 % to
95 %. On the hardware side, I learned how a Linux processor and a real-time microcontroller split the
work, and why safety limits belong in the firmware.

**What was the hardest part, and how did you solve it?**
Hardware problems that looked like software problems:
- **LEDs that didn't light:** the UNO Q's pins are 3.3 V, so blue and white LEDs need about 47 Ω,
  not 220 Ω.
- **A twitching servo:** powered from the board, and pulse timing disturbed by interrupts.
- **Flickering LEDs:** the dimming was timed by a busy main loop.
- **A corrupted build:** the board lost power mid-upload.

Each one was solved by measuring first (pin readbacks, benchmarks), then changing one thing at a
time.

**How did you use AI (Claude), and where did you have to check it?**
Claude wrote most of the software and ran the benchmarks on the board, while I built and wired the
snowman and tested every stage on the real hardware. I had to check its assumptions against reality
several times:
- Its first camera plan used an OpenCV module the board doesn't have.
- Its first resistor values were wrong for 3.3 V pins.
- One of its prompt "improvements" made the model measurably worse, so we reverted it.

Measuring everything is what kept us honest.

**What would you do differently?**
Plan power from the start: a separate servo supply and a wall charger instead of laptop USB. Also,
build the benchmark set on day one, so every change is judged by numbers rather than by one lucky
demo.

**How does this connect to the course?**
It uses every topic:
- MQTT for communication
- the LED matrix as an output
- a motor with firmware limits
- an IMU with filtering and tap detection
- a camera with a CNN detector
- a transformer LLM, which the second movie explains step by step using the transformer I built in
  a spreadsheet.

## How to replicate it

**Parts:**
| Part | Notes |
|---|---|
| Arduino UNO Q (4 GB) | Linux + STM32U585; the LED matrix is the sign |
| USB webcam (UVC) | plugged into the USB-C port |
| MPU-6050 breakout | in the hat: VCC → 3.3V, GND → GND, SDA → SDA, SCL → SCL |
| Hobby micro-servo | arm: signal → D9, red → 5V, brown → GND (470–1000 µF across 5V/GND recommended) |
| 5 LEDs + 5 × 47 Ω resistors | scarf: D2 blue, D3 white, D4 green, D5 green, D6 white (pin → 47 Ω → LED → GND) |
| Push button (optional) | e-stop: D12 ↔ GND |
| USB-C wall charger (≥ 2 A recommended) | laptop USB works but can make the servo twitch |

**Software setup:**
1. On the laptop: `git clone https://github.com/fgettelman/ME193`, then `git checkout final-project`
   and `cd final-project`.
2. Put the board on Wi-Fi and set up an SSH key: `ssh arduino@<board-ip>`.
3. `python3 deploy.py --setup-llm` installs llama.cpp and downloads Qwen2.5-0.5B on the board, as an
   auto-start service. Add `--all` to also get the two comparison models.
4. Download `ssd_mobilenet_v1_12.onnx` into `models/` (the command is in the README), then run
   `python3 deploy.py --models`.
5. `python3 deploy.py` uploads the app, compiles the sketch, and sets Snow-Q to start on boot.
6. `python3 tools/class_start.py` checks everything and runs the instructor's test. Then
   `tools/mqtt_pub -t ME193/q/fiona/cmd -m "/status"` sends a command, and
   `tools/mqtt_sub -t fiona -v` shows the replies.
7. Benchmarks: `python3 tools/bench_llm.py --url http://<board-ip>:8085 --grammar on|off`. Unit
   tests: `python3 tests/test_core.py` (26 tests).

**Physical build / CAD:** *[Fill in: what the snowman is made of and how it's assembled. There are no
CAD files, so describe the materials and add photos.]*
- Overall height ≤ 10 in.
- The UNO Q is held in front as the sign.
- The webcam is hidden behind a button or eye.
- The MPU-6050 is inside the top hat, with its 4 wires running down to the board.
- The servo is mounted at the shoulder, with the arm on its horn.
- The 5 LEDs are wrapped as the scarf.

**Documentation in the repo:**
- `README.md`: wiring diagram and run commands
- `NOTES.md`: every design decision, with the alternatives rejected
- `MEASUREMENTS.md`: all the data
- `writeup/`: this report and the movie scripts.
