"""
Decides what an incoming MQTT message is, without the LLM.

    "/status", "status"      -> CONTROL status  (answered in the MQTT thread, never waits)
    "/stop", "stop"          -> CONTROL stop
    "/bench", "/debug x", "/help"
    "llm: <command>"         -> forced LLM path (to demo/measure R4 through the model)
    'Type "Hi" on the LED matrix and then send back on MQTT on topic fiona message "I am done"'
                             -> FAST plan (regex, no model)
    anything else            -> LLM
"""

from __future__ import annotations

import re

import plan as P
import settings as S

Q = "\"'“”‘’"          # straight and curly quotes

WRITE_RE = re.compile(
    rf"^\s*(?:please\s+)?(?:type|write|show|display|put|print)\s+"
    rf"(?:[{Q}](?P<q>[^{Q}]{{1,40}})[{Q}]|(?P<w>\S{{1,40}}?))\s+"
    r"on\s+(?:the\s+|your\s+)?(?:led\s+)?(?:matrix|sign|screen|display)\b(?P<rest>.*)$",
    re.I | re.S)
TOPIC_RE = re.compile(r"\btopic\s+[\"']?([A-Za-z0-9_/\-]{1,64})", re.I)
MSG_RE = re.compile(rf"\b(?:message|msg|saying|says?)\s*:?\s*[{Q}]([^{Q}]{{1,120}})[{Q}]", re.I)
# What may follow "...on the matrix" for the fast path to still be sure what's meant.
REST_OK_RE = re.compile(
    r"^[\s,.!]*(?:(?:and\s+)?(?:then\s+)?(?:send|tell|reply|publish|say|let|report|message|notify)\b"
    r"(?:(?!\b(?:wave|scarf|arm|yaw|tilt|imu|visitor|presence|blink|light|turn)\b).)*)?[\s.!]*$",
    re.I | re.S)


def classify(text):
    """-> (kind, payload). kind in control | fast | llm | reject."""
    t = text.strip()
    if not t:
        return "reject", "empty message"
    if len(t) > S.MAX_MSG_CHARS:
        return "reject", f"message longer than {S.MAX_MSG_CHARS} characters"
    low = t.lower().rstrip(".!?")
    if low in ("/status", "status"):
        return "control", ("status", "")
    if low in ("/stop", "stop", "/estop", "e-stop"):
        return "control", ("stop", "")
    if low in ("/help", "help"):
        return "control", ("help", "")
    if low.startswith("/bench"):
        return "control", ("bench", low[6:].strip())
    if low.startswith("/debug"):
        return "control", ("debug", low[6:].strip())
    if low.startswith("/test"):
        return "control", ("test", low[5:].strip() or "all")
    if low.startswith("/resume"):
        return "control", ("resume", "")
    if low.startswith("llm:"):
        return "llm", t[4:].strip()
    if S.FAST_PATH:
        p = fast_plan(t)
        if p:
            return "fast", p
    return "llm", t


def fast_plan(text):
    """The instructor's fixed command shape -> plan, or None if not sure."""
    m = WRITE_RE.match(text)
    if not m:
        return None
    msg_text = (m.group("q") or m.group("w") or "").strip()
    rest = m.group("rest") or ""
    if not REST_OK_RE.match(rest):
        return None                      # "...and wave" etc.: let the LLM handle it
    steps = [{"skill": "sign_text", "args": {"text": msg_text}}]
    tm = TOPIC_RE.search(rest)
    mm = MSG_RE.search(rest)
    steps.append({"skill": "mqtt_reply",
                  "args": {"topic": tm.group(1) if tm else S.REPLY_TOPIC,
                           "msg": mm.group(1) if mm else "I am done"}})
    try:
        return P.validate({"steps": steps})
    except P.PlanError:
        return None
