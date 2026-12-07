"""
Talks to llama-server (llama.cpp) running on the board itself, over localhost HTTP.

Why a separate server process instead of llama-cpp-python inside the app:
- the app's container would have to compile llama.cpp on every rebuild;
- the model stays loaded (and its prompt cache warm) when the app restarts;
- a slow generation can never block the MQTT thread (different process).
Nothing here talks to the internet: the URLs are the board itself.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.request

import plan as P
import settings as S

SYSTEM = f"""You control Snow-Q, a small robot snowman. Turn the user's command into a JSON plan.
Output ONLY JSON: {{"steps": [ {{"skill": ..., "args": {{...}}}} ]}}
Skills:
{P.describe_skills()}

Rules:
- Use only these skills and argument values. At most {S.MAX_STEPS} steps.
- Do ONLY what the user asked. Never add extra steps (no waving unless asked).
- To answer a question, first read the value, then mqtt_reply with {{name}} in msg, e.g. "yaw is {{yaw}} deg".
- If the user asks to be told it is done, end with mqtt_reply msg "I am done".
- Reply topic is "{S.REPLY_TOPIC}" unless the user names another topic.
- If the command is impossible or unsafe, use only mqtt_reply to explain briefly.

Examples:
User: Type "Hi" on the LED matrix and then send back on MQTT on topic {S.NAME} message "I am done"
{{"steps":[{{"skill":"sign_text","args":{{"text":"Hi","speed":"med"}}}},{{"skill":"mqtt_reply","args":{{"topic":"{S.NAME}","msg":"I am done"}}}}]}}
User: what is your tilt? tell me on topic bob
{{"steps":[{{"skill":"imu_read","args":{{"field":"tilt"}}}},{{"skill":"mqtt_reply","args":{{"topic":"bob","msg":"tilt is {{tilt}} deg"}}}}]}}
User: make the scarf twinkle blue for 5 seconds
{{"steps":[{{"skill":"scarf","args":{{"mode":"twinkle","colors":["blue"],"speed":"med","duration_s":5}}}}]}}
User: how many visitors have you had?
{{"steps":[{{"skill":"visitor_count","args":{{}}}},{{"skill":"mqtt_reply","args":{{"topic":"{S.NAME}","msg":"I have had {{visitors}} visitors"}}}}]}}
User: open the garage door
{{"steps":[{{"skill":"mqtt_reply","args":{{"topic":"{S.NAME}","msg":"Sorry, I can't do that."}}}}]}}"""


def _gateway():
    """The container's default gateway (= the board) from /proc/net/route."""
    try:
        with open("/proc/net/route") as f:
            for line in f.readlines()[1:]:
                p = line.split()
                if p[1] == "00000000":
                    g = int(p[2], 16)
                    return ".".join(str((g >> (8 * i)) & 255) for i in range(4))
    except (OSError, IndexError, ValueError):
        pass
    return None


class LLM:
    def __init__(self, urls=None):
        gw = _gateway()
        self.urls = [u.replace("GATEWAY", gw) if gw else u
                     for u in (urls or S.LLM_URLS) if gw or "GATEWAY" not in u]
        self.url = None
        self.grammar = P.grammar()
        self.model = "?"
        self.warm = threading.Event()   # set by main.llm_keeper once the prompt cache is filled

    def _post(self, url, path, body, timeout):
        req = urllib.request.Request(url + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    def find(self):
        """First URL whose /health answers; None if the server isn't up."""
        for u in ([self.url] if self.url else []) + self.urls:
            try:
                with urllib.request.urlopen(u + "/health", timeout=1.5) as r:
                    if r.status == 200:
                        self.url = u
                        try:
                            with urllib.request.urlopen(u + "/v1/models", timeout=1.5) as m:
                                self.model = json.loads(m.read())["data"][0]["id"].split("/")[-1]
                        except Exception:
                            pass
                        return u
            except Exception:
                continue
        self.url = None
        return None

    def plan(self, command, use_grammar=None, timeout=None):
        """command -> (raw model text, timing dict). Raises if the server is down or times out."""
        use_grammar = S.USE_GRAMMAR if use_grammar is None else use_grammar
        if not self.url and not self.find():
            raise ConnectionError("LLM server not running (see setup/README in final-project)")
        body = {
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": command}],
            "temperature": 0,
            "max_tokens": S.LLM_MAX_TOKENS,
            "cache_prompt": True,
        }
        if use_grammar:
            body["grammar"] = self.grammar
        t0 = time.monotonic()
        r = self._post(self.url, "/v1/chat/completions", body, timeout or S.LLM_TIMEOUT_S)
        wall = time.monotonic() - t0
        text = r["choices"][0]["message"]["content"] or ""
        tm = r.get("timings", {})
        usage = r.get("usage", {})
        timing = {
            "wall_s": round(wall, 3),
            "prompt_ms": round(tm.get("prompt_ms", 0)),
            "prompt_tokens": tm.get("prompt_n", usage.get("prompt_tokens")),
            "prompt_tps": round(tm.get("prompt_per_second", 0), 1),
            "gen_ms": round(tm.get("predicted_ms", 0)),
            "gen_tokens": tm.get("predicted_n", usage.get("completion_tokens")),
            "gen_tps": round(tm.get("predicted_per_second", 0), 1),
            "finish": r["choices"][0].get("finish_reason"),
        }
        return text, timing
