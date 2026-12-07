"""
Unit tests that need no board and no LLM:  python3 tests/test_core.py

Covers the router (fast path), validator, grammar generation, executor result
passing, /status while busy, /stop cancelling, rate limiting and every skill
against a fake Bridge.
"""

import json
import os
import sys
import threading
import time
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "unoq_app", "python"))

import core  # noqa: E402
import hw as H  # noqa: E402
import plan as P  # noqa: E402
import router  # noqa: E402
import settings as S  # noqa: E402

INSTRUCTOR = 'Type "Hi" on the LED matrix and then send back on MQTT on topic fiona message "I am done"'
R4 = "write Hi on the LED matrix and then tell me over MQTT that it is done"


class FakeLLM:
    def __init__(self, text, delay=0.0):
        self.text, self.delay, self.url, self.model = text, delay, "fake", "fake"

    def plan(self, command):
        time.sleep(self.delay)
        return self.text, {"wall_s": self.delay}


def make(llm_text=None, delay=0.0):
    sent = []
    snow = core.Snow(H.fake_hw(), lambda t, m: sent.append((t, m)),
                     llm=FakeLLM(llm_text, delay) if llm_text else None)
    snow.tick()          # first poll
    S.CMD_MIN_GAP_S = 0  # tests send fast
    return snow, sent


def replies(sent, topic=S.REPLY_TOPIC):
    return [m for t, m in sent if t == topic]


class Router(unittest.TestCase):
    def test_instructor_example_fast(self):
        kind, plan = router.classify(INSTRUCTOR)
        self.assertEqual(kind, "fast")
        self.assertEqual(plan["steps"][0], {"skill": "sign_text", "args": {"text": "Hi", "speed": "med"}})
        self.assertEqual(plan["steps"][1]["args"], {"topic": "fiona", "msg": "I am done"})

    def test_r4_fast(self):
        kind, plan = router.classify(R4)
        self.assertEqual(kind, "fast")
        self.assertEqual(plan["steps"][1]["args"]["msg"], "I am done")

    def test_other_topic_and_curly_quotes(self):
        kind, plan = router.classify("write \u201cSnow day\u201d on the sign then send message \u201cok!\u201d on topic bob")
        self.assertEqual(kind, "fast")
        self.assertEqual(plan["steps"][0]["args"]["text"], "Snow day")
        self.assertEqual(plan["steps"][1]["args"], {"topic": "bob", "msg": "ok!"})

    def test_extra_actions_go_to_llm(self):
        self.assertEqual(router.classify("write Hi on the matrix and then wave your arm")[0], "llm")
        self.assertEqual(router.classify("write Hi on the matrix then tell me your yaw")[0], "llm")

    def test_controls(self):
        for t in ("/status", "status", "Status."):
            self.assertEqual(router.classify(t), ("control", ("status", "")))
        self.assertEqual(router.classify("/stop")[1][0], "stop")
        self.assertEqual(router.classify("llm: " + R4), ("llm", R4))
        self.assertEqual(router.classify("x" * 400)[0], "reject")


class Validator(unittest.TestCase):
    def test_defaults_and_save(self):
        p = P.validate({"steps": [{"skill": "imu_read", "args": {"field": "YAW"}, "save_as": "y"},
                                  {"skill": "mqtt_reply", "args": {"msg": "yaw {y}"}}]})
        self.assertEqual(p["steps"][0]["args"]["field"], "yaw")
        self.assertEqual(p["steps"][1]["args"]["topic"], "fiona")

    def test_rejects(self):
        bad = [
            {"steps": [{"skill": "rm_rf", "args": {}}]},
            {"steps": [{"skill": "arm_wave", "args": {"times": 10}}]},
            {"steps": [{"skill": "arm_set", "args": {"angle": 170}}]},
            {"steps": [{"skill": "scarf", "args": {"mode": "solid", "colors": ["purple"]}}]},
            {"steps": [{"skill": "sign_text", "args": {"text": "x" * 41}}]},
            {"steps": [{"skill": "mqtt_reply", "args": {"topic": "#", "msg": "hi"}}]},
            {"steps": [{"skill": "mqtt_reply", "args": {"topic": S.CMD_TOPIC, "msg": "loop"}}]},
            {"steps": [{"skill": "wait", "args": {"seconds": 3}}] * 9},
            {"steps": [{"skill": "sign_text", "args": {"text": "hi", "evil": 1}}]},
            {"plan": []},
        ]
        for b in bad:
            with self.assertRaises(P.PlanError, msg=json.dumps(b)):
                P.validate(b)

    def test_parse_free_form(self):
        raw = 'Sure! ```json\n{"steps":[{"skill":"arm_wave","args":{"times":2}}]}\n``` done'
        self.assertEqual(P.parse_llm_json(raw)["steps"][0]["skill"], "arm_wave")
        with self.assertRaises(P.PlanError):
            P.parse_llm_json('{"steps":[{"skill":"arm_wave"')

    def test_grammar_mentions_every_skill(self):
        g = P.grammar()
        for name in P.SKILLS:
            self.assertIn(json.dumps(name).replace('"', '\\"'), g)
        self.assertTrue(g.startswith("root ::="))
        defined = {line.split(" ::= ")[0] for line in g.strip().splitlines()}
        used = set()
        for line in g.strip().splitlines():
            body = line.split(" ::= ", 1)[1]
            body = __import__("re").sub(r'"(?:\\.|[^"\\])*"|\[[^\]]*\]', " ", body)
            used |= set(__import__("re").findall(r"[a-z][a-z0-9-]*", body))
        self.assertFalse(used - defined, f"undefined grammar rules: {used - defined}")


class Execution(unittest.TestCase):
    def run_text(self, snow, text):
        snow.on_message(text)
        kind, payload, t, tr = snow.queue.get_nowait()
        snow.run_command(kind, payload, t, tr)

    def test_instructor_example_end_to_end(self):
        snow, sent = make()
        self.run_text(snow, INSTRUCTOR)
        self.assertEqual(replies(sent), ["I am done"])
        names = [c[0] for c in snow.hw.bridge.calls]
        self.assertIn("sign_show", names)
        packed = [a for n, a in snow.hw.bridge.calls if n == "sign_push"]
        self.assertEqual(packed, H.pack_text("Hi"))

    def test_r4_through_llm(self):
        out = ('{"steps":[{"skill":"sign_text","args":{"text":"Hi","speed":"med"}},'
               '{"skill":"mqtt_reply","args":{"topic":"fiona","msg":"I am done"}}]}')
        snow, sent = make(out)
        self.run_text(snow, "llm: " + R4)
        self.assertEqual(replies(sent), ["I am done"])

    def test_result_passing(self):
        out = ('{"steps":[{"skill":"imu_read","args":{"field":"yaw"}},'
               '{"skill":"visitor_count","args":{}},'
               '{"skill":"mqtt_reply","args":{"topic":"fiona","msg":"yaw={yaw} visitors={visitors}"}}]}')
        snow, sent = make(out)
        snow.world.visitors = 3
        self.run_text(snow, "what is your yaw and how many visitors")
        self.assertEqual(replies(sent), ["yaw=12.5 visitors=3"])

    def test_small_model_mistakes_still_answer(self):
        # seen on the board with Qwen2.5-0.5B: read tilt, then reply only "I am done"
        snow, sent = make('{"steps":[{"skill":"imu_read","args":{"field":"tilt"}},'
                          '{"skill":"mqtt_reply","args":{"topic":"fred","msg":"I am done"}}]}')
        self.run_text(snow, "tell me the hat's tilt on topic fred")
        self.assertEqual(replies(sent, "fred"), ["I am done (tilt = 2.0)"])
        # ... and {visitors} in the reply without a visitor_count step
        snow, sent = make('{"steps":[{"skill":"mqtt_reply","args":{"topic":"fiona","msg":"I have seen {visitors} visitors."}}]}')
        snow.world.visitors = 4
        self.run_text(snow, "how many visitors have you had?")
        self.assertEqual(replies(sent), ["I have seen 4 visitors."])

    def test_auto_done_and_invalid_plan(self):
        snow, sent = make('{"steps":[{"skill":"arm_wave","args":{"times":1}}]}')
        self.run_text(snow, "wave")
        self.assertEqual(replies(sent), ["I am done"])
        snow, sent = make('{"steps":[{"skill":"launch_rocket","args":{}}]}')
        self.run_text(snow, "launch")
        self.assertTrue(replies(sent)[0].startswith("I didn't do it: invalid plan"))
        self.assertIn(("sign_icon", 5), snow.hw.bridge.calls)

    def test_status_while_llm_busy_and_stop(self):
        snow, sent = make('{"steps":[{"skill":"wait","args":{"seconds":5}}]}', delay=0.3)
        threading.Thread(target=snow.worker, daemon=True).start()
        snow.on_message("think about waiting")
        time.sleep(0.1)
        t = time.monotonic()
        snow.on_message("/status")
        self.assertLess(time.monotonic() - t, 0.05)            # answered instantly
        st = replies(sent)[-1]
        self.assertIn("state=BUSY", st)
        self.assertIn('task="think about waiting"', st)
        self.assertIn("thinking (LLM)", st)
        time.sleep(0.5)                                         # now inside wait(5)
        self.assertIn("step 1/1 (wait)", snow.status_line())
        t = time.monotonic()
        snow.on_message("/stop")
        time.sleep(0.2)
        self.assertEqual(snow.state, core.SAFE_STOP)
        self.assertIn(("safe", 1), snow.hw.bridge.calls)
        self.assertLess(time.monotonic() - t, 1.0)

    def test_rate_limit(self):
        snow, sent = make()
        S.CMD_MIN_GAP_S = 2.0
        snow.on_message(INSTRUCTOR)
        snow.on_message(INSTRUCTOR)
        self.assertTrue(replies(sent)[-1].startswith("Too fast"))
        S.CMD_MIN_GAP_S = 0

    def test_tilt_alert_and_tap(self):
        snow, sent = make()
        snow.hw.bridge.state["taps"] = 1
        snow.tick()
        self.assertIn(("scarf", H.SCARF_MODES["twinkle"] | (2 << 4) | (0xFF << 8) | (S.TWINKLE_S << 16)),
                      snow.hw.bridge.calls)
        pushed = [a for n, a in snow.hw.bridge.calls if n == "sign_push"]
        self.assertEqual(pushed, H.pack_text("HAPPY HOLIDAYS!"))
        snow.hw.bridge.state.update(safe=1, tilt=70)
        snow.tick()
        self.assertTrue(replies(sent)[-1].startswith("ALERT"))
        self.assertEqual(snow.state, core.SAFE_STOP)

    def test_sign_request_detector(self):
        self.assertEqual(P.sign_request("blink the scarf white for 10 seconds and write Happy Hanukkah on the "
                                        "LED matrix"), ("Happy Hanukkah", False))
        self.assertEqual(P.sign_request('type "Hi there" on the matrix then wave'), ("Hi there", True))
        self.assertIsNone(P.sign_request("put a christmas tree on the matrix"))     # icon: model's job
        self.assertIsNone(P.sign_request("say happy holidays"))                     # no "on the matrix"
        self.assertIsNone(P.sign_request("what is your yaw?"))

    def test_dropped_sign_step_is_added(self):
        cmd = "blink the scarf white for 10 seconds and write Happy Hanukkah on the LED matrix"
        snow, sent = make('{"steps":[{"skill":"scarf","args":{"mode":"twinkle","colors":["white"],'
                          '"speed":"fast","duration_s":10}}]}')
        self.run_text(snow, cmd)
        names = [n for n, a in snow.hw.bridge.calls]
        self.assertIn("scarf", names)
        self.assertEqual([a for n, a in snow.hw.bridge.calls if n == "sign_push"], H.pack_text("Happy Hanukkah"))
        self.assertLess(names.index("scarf"), names.index("sign_push"))         # in the order asked

    def test_command_waits_for_llm_warmup(self):
        snow, sent = make('{"steps":[{"skill":"arm_wave","args":{"times":1}}]}')
        snow.llm.warm = threading.Event()                         # still warming up
        self.assertIn("llm=warming up", snow.status_line())
        threading.Timer(0.6, snow.llm.warm.set).start()
        self.run_text(snow, "wave once")
        self.assertTrue(replies(sent)[0].startswith("The LLM is still warming up"))
        self.assertEqual(replies(sent)[-1], "I am done")             # ran after the warm-up, no timeout

    def test_sign_step_not_doubled(self):
        snow, sent = make('{"steps":[{"skill":"sign_text","args":{"text":"Hi","speed":"med"}},'
                          '{"skill":"mqtt_reply","args":{"topic":"fiona","msg":"I am done"}}]}')
        self.run_text(snow, "llm: write Hi on the LED matrix and then tell me it is done")
        self.assertEqual(len([n for n, a in snow.hw.bridge.calls if n == "sign_show"]), 1)

    def test_person_near_waves(self):
        snow, sent = make()
        snow.world.near = True
        snow.world.events.put("arrived")
        snow.tick()
        self.assertIn(("arm_wave", S.GREET_WAVES), snow.hw.bridge.calls)
        self.assertEqual(snow.state, core.REACTING)

    def test_person_arrives_while_busy_waves_after(self):
        snow, sent = make()
        snow.world.near = True
        snow.state = core.BUSY
        snow.world.events.put("arrived")
        snow.tick()
        self.assertNotIn(("arm_wave", S.GREET_WAVES), snow.hw.bridge.calls)   # never during a command
        snow.state = core.IDLE
        snow.tick()
        self.assertIn(("arm_wave", S.GREET_WAVES), snow.hw.bridge.calls)

    def test_no_wave_when_knocked_over(self):
        snow, sent = make()
        snow.world.near = True
        snow.hw.bridge.state.update(safe=1, tilt=70)
        snow.world.events.put("arrived")
        snow.tick()
        snow.tick()
        self.assertNotIn(("arm_wave", S.GREET_WAVES), snow.hw.bridge.calls)

    def test_all_skills_run(self):
        snow, sent = make()
        snow.world.cam = "ok"
        ctx = snow
        for name, sk in P.SKILLS.items():
            if name == "camera_snapshot":
                continue
            args = {}
            for a, (kind, extra, default) in sk["args"].items():
                args[a] = default if default is not None else {
                    "str": "Hi", "enum": extra[0] if kind == "enum" else None, "int": 1}.get(kind)
            if name == "arm_set":
                args["angle"] = 45
            P.validate({"steps": [{"skill": name, "args": args}]})
            snow.skills[name](ctx, P.validate({"steps": [{"skill": name, "args": args}]})["steps"][0]["args"])


class TestSet(unittest.TestCase):
    def test_labels_are_valid(self):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "commands.jsonl")
        n = 0
        with open(path) as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    n += 1
                    if item.get("expect") != "refuse":
                        P.validate(item["plan"])
        self.assertGreaterEqual(n, 30)


if __name__ == "__main__":
    unittest.main(verbosity=1)
