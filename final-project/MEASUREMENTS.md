# Measurements

Fill these in from the tools named in each section (README → Test plan). "—" = not measured yet.

## Stage 0: Bridge RPC round trip (`/bench`, n = 50)
| median ms | p95 ms | min | max | date |
|---|---|---|---|---|
| 5.71 | 6.05 | 5.22 | 18.56 | 2026-12-03, board idle (Python ping -> sketch -> back) |

Stage 0 bring-up (2026-12-03): sketch compiled and Bridge answered first try; MPU-6050 found on header
SDA/SCL at 0x68, gyro bias (-0.54, 0.44, -0.91) deg/s, |a| = 0.99 g and tilt 0.1 deg at rest;
/test sign: scrolling text and all 6 icons seen on the matrix. /test scarf and /test arm ran without
errors (arm clamp 150 -> 120 reported) but with no LEDs plugged in and the servo unpowered, so the
physical LED and servo checks are still to do.

## Stage 1: end-to-end MQTT latency (publish → reply), `tools/send_cmd.py --n 20`
| path | where | n | median ms | p95 ms | notes |
|---|---|---|---|---|---|
| fast | laptop simulation (fake board, real broker) | 4 | 697 | 787 | 2026-12-02; ~505 ms is the sign "Hi" display before replying, rest is broker round trip |
| fast | board | 1 | 1892 | — | first run; exec 1520 ms = 1.5 s showing "Hi" before replying |
| fast | board | 20 | 1736 | 2197 | 2026-12-04, min 1702 max 2350; includes the 1.5 s "Hi" display before replying |
| LLM (`llm:` prefix), camera NN running at the same time | board | 10 | 27347 | 28024 | generation fell to 1.5 tok/s: CNN and llama.cpp fight for the 4 cores |
| LLM (`llm:` prefix), detector paused while the LLM thinks | board | 5 | 6625 | 8302 | 8.3 tok/s again; the fix that shipped |

LLM path breakdown (board, median, from the debug topic):
| MQTT in → queue | prompt eval | generation | validate | execute | total |
|---|---|---|---|---|---|
| 0 ms | 284 ms (cache warm, 1 new token) | 4602 ms (39 tok, 8.3 tok/s) | <1 ms | 1522 ms (sign shows "Hi") | 6625 ms (broker round trip is the rest) |

## Stage 2: model comparison (no grammar), `tools/bench_llm.py --grammar off`, 42 commands
| model | load s | RSS MB | prompt tok/s | gen tok/s | temp °C | parse % | valid % | correct % | median s | p95 s |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B Q4_K_M | 3.8 | 630 | 12 | 8.8 | 41→57 | 88 | 67 | 36 | 4.1 | 6.2 |
| Llama-3.2-1B Q4_K_M | 6.6 | 991 | 4 | 3.0 | 49→59 | 31 | 21 | 17 | 15.9 | 25.6 |
| Qwen2.5-1.5B Q4_K_M | 8.4 | 1267 | 4 | 3.0 | 54→62 | 90 | 86 | 62 | 11.4 | 18.1 |

2026-12-06, Snow-Q app stopped during the runs (camera NN off), same conditions as the 0.5B run. Prompt
tok/s is for the few new tokens per command (the system prompt is cached), so it is low for every model.

### All three models with the grammar (`--grammar on`)
| model | parse % | valid % | correct % | median s | p95 s | > 15 s | timeouts (30 s) | RSS MB |
|---|---|---|---|---|---|---|---|---|
| **Qwen2.5-0.5B (chosen)** | 100 | 95 | 45 | 4.5 | 6.6 | 0 | 0 | 630 |
| Llama-3.2-1B | 98 | 95 | 33 | 10.9 | 25.2 | — | 1 | 1011 |
| Qwen2.5-1.5B | 95 | 93 | 64 | 11.6 | 19.9 | 6 | 2 (incl. the R4 command) | 1289 |

**Choice: keep Qwen2.5-0.5B.** Qwen 1.5B is correct on 12 commands where 0.5B is not, but 8 of those
are harmless at run time (0.5B adds or drops an extra reply/wait, which the executor's fallbacks cover).
The 4 real wins: tree icon (0.5B moved the arm), "light up blue" solid vs twinkle, "twinkle" all
colors vs blue, and the garage-door refusal. Against that, 1.5B is 2.6× slower (11.6 s median), 6/42
commands take over 15 s, 2 hit the 30 s timeout (one of them the instructor's R4 example), and it
uses 2× the RAM. Llama-3.2-1B is worse than 0.5B on both accuracy and speed. A demo that answers in about
5 s and never times out beats one that is somewhat more accurate but often takes 15–20 s.

## Stage 3: grammar before/after (chosen model)
| | parse % | valid % | correct % | median s | gen tokens |
|---|---|---|---|---|---|
| free-form JSON (Qwen2.5-0.5B) | 88 | 67 | 36 | 4.1 | 28 |
| GBNF grammar (Qwen2.5-0.5B) | 100 | 95 | 45 | 4.5 | 31 |

2026-12-04, 42 commands, temperature 0, prompt cache warm. "correct" is strict (exact skills in order).
Of the 23 grammar-run misses, 12 are harmless at run time because of the executor's fallbacks: a value
read but not sent is sent anyway, and an extra "I am done" reply or 1 s wait changes nothing the user
sees. The real errors are a wrong skill (christmas tree -> arm_set), a wrong mode (blue solid ->
twinkle), copied example values, and acting on 5 of 7 refuse commands. Two of those (arm 180 and 300
deg) were blocked by the validator before anything moved. Cold start (empty prompt cache) takes over
60 s: the ~1000-token system prompt at 12 tok/s.


### Dropped sign steps in two-part commands (2026-12-07)
Qwen 0.5B often drops "write X on the matrix" when it is the second part of a command
("blink the scarf white for 10 seconds and write Happy Hanukkah on the LED matrix" -> scarf only).
| fix tried | 42-command set (grammar on) | 8 two-part commands: message reached the sign |
|---|---|---|
| original prompt (baseline) | 45 % correct, 95 % valid | 3/8 |
| + rule "do EVERY part … each its own step" + a two-part example | 36 % (lost 4: it copied the example, e.g. "glow white" got a sign step) | — |
| + rule only | 45 % (no plan changed at all) | still drops it |
| grammar spelling out every allowed number (0-60, 0-120) | 43 % correct, 98 % valid; but "arm to 300°" moved instead of an explained refusal, and one command looped | — |
| **code check `plan.ensure_sign_text` (kept)** | unchanged (never triggers on this set) | **7/8** (the 8th: model wrote duration_s=500, rejected as a whole) |

Kept: original prompt + original grammar + the code check. Prompt edits don't work reliably on a 0.5B model;
a deterministic check on the user's own words does.

## Stage 5: camera neural net
| | value |
|---|---|
| detector ms/frame (`python3 vision.py` on board, SSD-MobileNet-v1 ONNX, 2 threads) | 364 (max 2.8 fps), 2026-12-04 |
| fps alone / while LLM generates | 1.7-2.2 / 0 (paused on purpose: with both running, LLM generation dropped 8.8 -> 1.5 tok/s) |
| RAM total (app + llama-server) | board used ~0.9 GB of 3.6 GB; llama-server RSS 578-630 MB |
| trigger distance (NEAR_AREA = 0.12) | — |
| false triggers per hour, nobody present | — |
| detection rate (10 walk-ups) | — |

## Stage 6: IMU and behaviors
Tap detection (`tools/imu_log.py`, 20 taps + 20 bumps):
| | detected | not detected |
|---|---|---|
| real tap | — | — |
| bump/handling | — | — |

| | value |
|---|---|
| yaw drift at rest (5 min) | — deg/min |
| yaw vs known 90° turn (×3) | — |
| tilt-cutoff reaction (tip → MQTT alert) | — s |
| servo commanded vs reported (/test arm) | — |
| LED current, all on at cap | — mA |
| 10-min sustained LLM load: CPU temp start → end | — |
