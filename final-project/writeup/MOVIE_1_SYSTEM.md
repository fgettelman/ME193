# Movie 1: How Snow-Q works (1-minute stop-motion, no voice-over)

**Length:** 60 seconds. **No voice-over:** the story is told with paper caption cards and
movement. Music is optional.
**Frame rate:** film at 10 frames per second (fps), so 60 s is about 600 frames. A held caption
card can be one photo repeated for 2–3 s in the editor. That saves most of the frames.

**Props to make first:**
- the snowman (real)
- the UNO Q (real; its LED matrix is the sign)
- a laptop
- a paper envelope (the message)
- a paper cloud labelled `test.mosquitto.org`
- a paper "brain" box labelled `LLM: Qwen 0.5B (on the board)`
- a paper gate with a ✓ / ✗ stamp (the validator)
- a paper bridge labelled `Bridge`
- a small paper person
- 10 caption cards (the text is in each shot below)

| # | Time | Film (what moves) | Caption card |
|---|---|---|---|
| 1 | 0:00–0:05 | Paper snowflakes fall onto the table and push together until the real snowman is revealed. | **SNOW-Q**<br>an AI snowman that runs entirely on an Arduino UNO Q |
| 2 | 0:05–0:11 | Laptop screen shows a command being typed. The envelope "Type Hi on the LED matrix…" slides out of the laptop, up through the cloud, and down to the snowman. | **1. A command arrives over MQTT**<br>topic ME193/q/fiona/cmd |
| 3 | 0:11–0:17 | The envelope reaches a fork. "Type Hi…" takes a short straight arrow (shortcut). A second envelope, "wave twice", goes into the brain box. | **2. Simple commands take a shortcut.**<br>Everything else goes to the LLM on the board. |
| 4 | 0:17–0:25 | Small cards come out of the brain one by one: `arm_wave ×2`, `mqtt_reply "done"`. They pass through the gate and get a ✓ stamp. A third card, `arm_set 300°`, gets ✗ and falls off the table. | **3. The LLM only writes a plan.**<br>Code checks every step before anything moves. |
| 5 | 0:25–0:31 | The ✓ cards walk across the paper bridge from a box labelled "Linux" to a box labelled "Microcontroller". | **4. The microcontroller drives the hardware.**<br>It has its own hard limits (arm 0–120°). |
| 6 | 0:31–0:38 | Real footage, one action per frame burst: the LED matrix scrolls **Hi**, the arm waves twice, the scarf LEDs twinkle. | **5. Sign · arm · scarf** |
| 7 | 0:38–0:43 | A reply envelope "I am done" travels back up through the cloud to the laptop. A small card "/status" flies in and is answered instantly: "RUNNING \| BUSY…". | **6. It replies on topic fiona.**<br>/status works even while it's busy. |
| 8 | 0:43–0:50 | The paper person walks up to the snowman, one step per frame. A green box is drawn around them (or show the laptop camera window). The arm waves, the matrix shows **HI!**, the scarf lights up. | **Camera + neural net (SSD-MobileNet):**<br>someone comes close → it waves |
| 9 | 0:50–0:55 | A finger taps the hat. The scarf twinkles and the matrix scrolls **HAPPY HOLIDAYS!** Then the snowman tips over: everything goes dark and the matrix shows **!** | **IMU in the hat:**<br>tap → twinkle · tipped over → safe stop |
| 10 | 0:55–1:00 | The snowman stands back up. All the paper props slide off screen. | **Everything runs on the board. No cloud AI.**<br>github.com/fgettelman/ME193 (final-project) |

**Tips:**
- Hold each caption long enough to read it twice, about 2–3 s.
- Keep the camera on a stand and the lighting fixed, so the frames don't flicker.
- For shot 6 you can film normal video and drop the frame rate to 10 fps, so it matches the stop-motion.
- After the tip-over in shot 9, stand the snowman upright and hold it still for 2 s. It leaves safe mode by itself and posts "Snow-Q is upright again" on `fiona`.
