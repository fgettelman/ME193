# Measurements

Fill these in from the tools named in each section (README → Test plan). "—" = not measured yet.

## Stage 0: Bridge RPC round trip (`/bench`, n = 50)
| median ms | p95 ms | min | max |
|---|---|---|---|
| — | — | — | — |

## Stage 1: end-to-end MQTT latency (publish → reply), `tools/send_cmd.py --n 20`
| path | where | n | median ms | p95 ms | notes |
|---|---|---|---|---|---|
| fast | laptop simulation (fake board, real broker) | 4 | 697 | 787 | 2026-12-02; ~505 ms is the sign "Hi" display before replying, rest is broker round trip |
| fast | board | 20 | — | — | |
| LLM (`llm:` prefix) | board | 10 | — | — | |

LLM path breakdown (board, median, from the debug topic):
| MQTT in → queue | prompt eval | generation | validate | execute | total |
|---|---|---|---|---|---|
| — | — | — | — | — | — |

## Stage 2: model comparison (no grammar), `tools/bench_llm.py --grammar off`, 42 commands
| model | load s | RSS MB | prompt tok/s | gen tok/s | temp °C | parse % | valid % | correct % | median s | p95 s |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B Q4_K_M | — | — | — | — | — | — | — | — | — | — |
| Llama-3.2-1B Q4_K_M | — | — | — | — | — | — | — | — | — | — |
| Qwen2.5-1.5B Q4_K_M | — | — | — | — | — | — | — | — | — | — |

## Stage 3: grammar before/after (chosen model)
| | parse % | valid % | correct % | median s | gen tokens |
|---|---|---|---|---|---|
| free-form JSON | — | — | — | — | — |
| GBNF grammar | — | — | — | — | — |

## Stage 5: camera neural net
| | value |
|---|---|
| detector ms/frame (`python3 vision.py` on board) | — |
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
