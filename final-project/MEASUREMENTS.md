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
| fast | board | 20 | — | — | |
| LLM (`llm:` prefix) | board | 10 | — | — | |

LLM path breakdown (board, median, from the debug topic):
| MQTT in → queue | prompt eval | generation | validate | execute | total |
|---|---|---|---|---|---|
| — | — | — | — | — | — |

## Stage 2: model comparison (no grammar), `tools/bench_llm.py --grammar off`, 42 commands
| model | load s | RSS MB | prompt tok/s | gen tok/s | temp °C | parse % | valid % | correct % | median s | p95 s |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B Q4_K_M | 3.8 | 630 | 12 | 8.8 | 41→57 | 88 | 67 | 36 | 4.1 | 6.2 |
| Llama-3.2-1B Q4_K_M | — | — | — | — | — | — | — | — | — | — |
| Qwen2.5-1.5B Q4_K_M | — | — | — | — | — | — | — | — | — | — |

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

## Stage 5: camera neural net
| | value |
|---|---|
| detector ms/frame (`python3 vision.py` on board, SSD-MobileNet-v1 ONNX, 2 threads) | 364 (max 2.8 fps), 2026-12-04 |
| fps alone / while LLM generates | — / — |
| RAM total (app + llama-server) | — |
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
