"""
Stage 2/3 benchmark: run tests/commands.jsonl through a llama-server and score the plans.

    # on the laptop, against the board's server (port 8085):
    python3 tools/bench_llm.py --url http://10.247.137.128:8085 --grammar off --tag qwen0.5-free
    python3 tools/bench_llm.py --url http://10.247.137.128:8085 --grammar on  --tag qwen0.5-grammar
    # add --ssh arduino@10.247.137.128 to also log llama-server RAM (RSS) and CPU temperature

Scores per command:
  parse   = output contains a JSON object
  valid   = it passes the validator (allowlist, types, ranges)
  correct = same skills in the same order with the labelled key args
            (mqtt_reply msg: must reference the earlier result {var} when the label does,
             and say "done" when the label does; text compare ignores case)
  refuse  = for impossible/unsafe commands: no actuator step at all
Writes results/bench_<tag>.jsonl and prints a summary row for MEASUREMENTS.md.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "unoq_app", "python"))

import plan as P  # noqa: E402
from llm import LLM  # noqa: E402

ACTUATORS = {"sign_text", "sign_icon", "scarf", "arm_wave", "arm_set", "camera_snapshot", "imu_calibrate"}
IGNORE = {("sign_text", "speed"), ("scarf", "speed")}


def correct(got, want):
    g, w = got["steps"], want["steps"]
    if [s["skill"] for s in g] != [s["skill"] for s in w]:
        return False, "skills " + ",".join(s["skill"] for s in g)
    saved = set()
    for gs, ws in zip(g, w):
        sk = gs["skill"]
        for k, wv in ws["args"].items():
            gv = gs["args"].get(k)
            if (sk, k) in IGNORE:
                continue
            if sk == "scarf" and k == "duration_s" and wv == 0:
                continue
            if sk == "mqtt_reply" and k == "msg":
                if "{" in wv and not any("{" + v + "}" in gv for v in saved):
                    return False, f"reply doesn't use a result: {gv!r}"
                if "done" in wv.lower() and "done" not in gv.lower():
                    return False, f"reply doesn't say done: {gv!r}"
                continue
            if isinstance(wv, str) and isinstance(gv, str):
                if wv.lower() != gv.lower():
                    return False, f"{sk}.{k}={gv!r} want {wv!r}"
            elif isinstance(wv, list):
                if sorted(wv) != sorted(gv or []):
                    return False, f"{sk}.{k}={gv} want {wv}"
            elif gv != wv:
                return False, f"{sk}.{k}={gv} want {wv}"
        name = gs.get("save_as") or P.default_save_name(sk, gs["args"])
        if name:
            saved.add(name)
        saved.add("value")
    return True, ""


def board_stats(ssh):
    if not ssh:
        return {}
    cmd = ("ps -C llama-server -o rss= | head -1; cat /sys/class/thermal/thermal_zone0/temp; "
           "free -m | awk '/Mem:/{print $3}'")
    try:
        out = subprocess.run(["ssh", ssh, cmd], capture_output=True, text=True, timeout=10).stdout.split()
        return {"llm_rss_mb": round(int(out[0]) / 1024), "cpu_temp_c": round(int(out[1]) / 1000, 1),
                "ram_used_mb": int(out[2])}
    except Exception as e:
        return {"stats_error": str(e)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--grammar", choices=["on", "off"], default="on")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--ssh", help="arduino@<board ip> to read RAM and temperature")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--sign-check", action="store_true",
                    help="also apply the code-side check that adds a dropped sign step (what Snow-Q runs)")
    a = ap.parse_args()

    llm = LLM([a.url])
    if not llm.find():
        raise SystemExit(f"no llama-server at {a.url}")
    with open(os.path.join(HERE, "..", "tests", "commands.jsonl")) as f:
        items = [json.loads(line) for line in f if line.strip()][:a.limit]
    before = board_stats(a.ssh)
    rows = []
    llm.plan("wave once", use_grammar=a.grammar == "on", timeout=300)   # warm the prompt cache (cold = slow on 1.5B)
    for it in items:
        row = {"cmd": it["cmd"], "parse": False, "valid": False, "correct": False}
        try:
            raw, tm = llm.plan(it["cmd"], use_grammar=a.grammar == "on")
            row.update(raw=raw, **tm)
            obj = P.parse_llm_json(raw)
            row["parse"] = True
            plan = P.validate(obj)
            row["valid"] = True
            if a.sign_check:
                plan, row["sign_added"] = P.ensure_sign_text(it["cmd"], plan)
            if it.get("expect") == "refuse":
                row["correct"] = not any(s["skill"] in ACTUATORS for s in plan["steps"])
                row["why"] = "" if row["correct"] else "acted on a refuse command"
            else:
                row["correct"], row["why"] = correct(plan, it["plan"])
        except P.PlanError as e:
            row["why"] = str(e)
        except Exception as e:
            row["why"] = f"{type(e).__name__}: {e}"
        rows.append(row)
        mark = "OK " if row["correct"] else ("val" if row["valid"] else ("prs" if row["parse"] else "BAD"))
        print(f"{mark} {row.get('wall_s', 0):5.1f}s {it['cmd'][:60]:60s} {row.get('why', '')}")
    after = board_stats(a.ssh)

    os.makedirs(os.path.join(HERE, "..", "results"), exist_ok=True)
    with open(os.path.join(HERE, "..", "results", f"bench_{a.tag}.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    n = len(rows)
    pct = lambda k: 100 * sum(r[k] for r in rows) / n  # noqa: E731
    walls = sorted(r.get("wall_s", 0) for r in rows if "wall_s" in r)
    med = lambda k: statistics.median([r[k] for r in rows if r.get(k)] or [0])  # noqa: E731
    p95 = walls[min(len(walls) - 1, int(round(0.95 * len(walls))) - 1)] if walls else 0
    print(f"\n{llm.model} grammar={a.grammar} sign_check={a.sign_check} n={n}"
          + (f", sign step added {sum(bool(r.get('sign_added')) for r in rows)}x" if a.sign_check else ""))
    print("| model | grammar | parse % | valid % | correct % | latency median s | p95 s | "
          "prompt tok/s | gen tok/s | gen tokens | RSS MB | temp C |")
    print(f"| {llm.model} | {a.grammar} | {pct('parse'):.0f} | {pct('valid'):.0f} | {pct('correct'):.0f} | "
          f"{statistics.median(walls) if walls else 0:.1f} | {p95:.1f} | {med('prompt_tps'):.0f} | "
          f"{med('gen_tps'):.1f} | {med('gen_tokens'):.0f} | {after.get('llm_rss_mb', '?')} | "
          f"{before.get('cpu_temp_c', '?')}->{after.get('cpu_temp_c', '?')} |")


if __name__ == "__main__":
    main()
