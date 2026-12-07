"""
Skills, plans, the validator, the grammar and the executor.

    LLM (or the fast path) -> plan dict -> validate() -> Executor.run()

The LLM never touches hardware. It only writes a plan like
    {"steps": [{"skill": "sign_text", "args": {"text": "Hi", "speed": "med"}},
               {"skill": "mqtt_reply", "args": {"topic": "fiona", "msg": "I am done"}}]}
which is checked against SKILLS (allowlist, types, ranges, <= MAX_STEPS) before
anything runs. The same SKILLS table generates the GBNF grammar, so the grammar,
the validator and the prompt can never disagree.
"""

from __future__ import annotations

import json
import re
import time

import settings as S

COLORS = sorted(set(S.SCARF_COLORS) - {"none"}) + ["all"]   # "none" = unused pin
SPEEDS = ["slow", "med", "fast"]
ICONS = ["snowflake", "heart", "smile", "tree", "check", "question"]
FIELDS = ["yaw", "pitch", "roll", "tilt", "accel"]

# arg spec: (type, extra, default).  type: str(max len) | enum(choices) | int((lo, hi))
#           | colors(max n) | topic
SKILLS = {
    "sign_text": {"args": {"text": ("str", 40, None), "speed": ("enum", SPEEDS, "med")},
                  "doc": "write/scroll text on the LED matrix sign"},
    "sign_icon": {"args": {"name": ("enum", ICONS, None)},
                  "doc": "show a picture on the LED matrix sign"},
    "scarf": {"args": {"mode": ("enum", ["off", "solid", "glow", "twinkle"], None),
                       "colors": ("colors", 4, ["all"]),
                       "speed": ("enum", SPEEDS, "med"),
                       "duration_s": ("int", (0, 60), 0)},
              "doc": "light-up scarf; twinkle = blink randomly; duration_s 0 = stay on"},
    "arm_wave": {"args": {"times": ("int", (1, 5), 1)}, "doc": "wave the arm", "returns": None},
    "arm_set": {"args": {"angle": ("int", (S.ARM_MIN, S.ARM_MAX), None)},
                "doc": f"move the arm to an angle ({S.ARM_MIN}-{S.ARM_MAX} deg)", "returns": "angle"},
    "imu_read": {"args": {"field": ("enum", FIELDS, None)},
                 "doc": "read the hat IMU (degrees, or g for accel)", "returns": "<field>"},
    "imu_calibrate": {"args": {}, "doc": "re-zero the IMU (hold still)", "returns": "bias"},
    "presence": {"args": {}, "doc": "is someone near? (camera)", "returns": "near"},
    "visitor_count": {"args": {}, "doc": "how many visitors so far", "returns": "visitors"},
    "camera_snapshot": {"args": {}, "doc": "save a picture on the board (never sent)", "returns": "path"},
    "wait": {"args": {"seconds": ("int", (1, 10), None)}, "doc": "pause"},
    "mqtt_reply": {"args": {"topic": ("topic", None, S.REPLY_TOPIC), "msg": ("str", 120, None)},
                   "doc": "send a message over MQTT; {name} inserts an earlier result"},
}

TOPIC_RE = re.compile(r"^[A-Za-z0-9_/\-]{1,64}$")
PRINTABLE_RE = re.compile(r'^[ !#-\[\]-~]*$')        # printable ASCII except " and \
SAVE_RE = re.compile(r"^[a-z][a-z_]{0,15}$")


class PlanError(ValueError):
    pass


def default_save_name(skill, args):
    r = SKILLS[skill].get("returns")
    if r == "<field>":
        return args["field"]
    return r


# --- Validator ----------------------------------------------------------------

def _check_arg(skill, name, spec, value):
    kind, extra, _ = spec
    where = f"{skill}.{name}"
    if kind == "str":
        if not isinstance(value, str):
            raise PlanError(f"{where} must be text")
        value = value.strip()
        if not value or len(value) > extra:
            raise PlanError(f"{where} must be 1-{extra} characters")
        if not PRINTABLE_RE.match(value):
            raise PlanError(f"{where} has characters the sign can't show")
        return value
    if kind == "enum":
        v = str(value).strip().lower()
        if v not in extra:
            raise PlanError(f"{where}={value!r} not one of {extra}")
        return v
    if kind == "int":
        lo, hi = extra
        if isinstance(value, bool) or not isinstance(value, (int, float)) and not (
                isinstance(value, str) and value.strip().lstrip("-").isdigit()):
            raise PlanError(f"{where} must be a number")
        v = int(float(value))
        if not lo <= v <= hi:
            raise PlanError(f"{where}={v} outside {lo}-{hi}")
        return v
    if kind == "colors":
        vals = value if isinstance(value, list) else [value]
        out = []
        for c in vals:
            c = str(c).strip().lower()
            if c not in COLORS:
                raise PlanError(f"{where}: no {c!r} LEDs (have {COLORS})")
            if c not in out:
                out.append(c)
        if not 1 <= len(out) <= extra:
            raise PlanError(f"{where} needs 1-{extra} colors")
        return out
    if kind == "topic":
        v = str(value).strip()
        if not TOPIC_RE.match(v) or v == S.CMD_TOPIC:
            raise PlanError(f"{where}={v!r} is not an allowed reply topic")
        return v
    raise PlanError(f"bad spec for {where}")


def validate(plan):
    """Plan dict from the LLM -> clean plan (defaults filled in), or PlanError."""
    if not isinstance(plan, dict) or not isinstance(plan.get("steps"), list):
        raise PlanError('plan must be {"steps": [...]}')
    steps = plan["steps"]
    if len(steps) > S.MAX_STEPS:
        raise PlanError(f"{len(steps)} steps (max {S.MAX_STEPS})")
    clean = []
    for i, st in enumerate(steps, 1):
        if not isinstance(st, dict):
            raise PlanError(f"step {i} is not an object")
        skill = str(st.get("skill", "")).strip()
        if skill not in SKILLS:
            raise PlanError(f"step {i}: unknown skill {skill!r}")
        args = st.get("args") or {}
        if not isinstance(args, dict):
            raise PlanError(f"step {i}: args must be an object")
        spec = SKILLS[skill]["args"]
        extra = set(args) - set(spec)
        if extra:
            raise PlanError(f"step {i}: {skill} has no argument(s) {sorted(extra)}")
        out = {}
        for name, sp in spec.items():
            if name in args and args[name] is not None:
                out[name] = _check_arg(skill, name, sp, args[name])
            elif sp[2] is not None:
                out[name] = sp[2]
            else:
                raise PlanError(f"step {i}: {skill} needs {name}")
        step = {"skill": skill, "args": out}
        save = st.get("save_as")
        if save:
            if not SAVE_RE.match(str(save)):
                raise PlanError(f"step {i}: bad save_as {save!r}")
            step["save_as"] = str(save)
        clean.append(step)
    return {"steps": clean}


# --- safety net for the small model: "write X on the matrix" must reach the sign ---------------
# Qwen 0.5B sometimes drops the sign step from two-part commands ("blink white for 10 s and write
# Happy Hanukkah on the LED matrix" -> scarf only). The sign text is easy to find in the command
# itself, so if the plan has no sign step, add one. Only for an explicit "<verb> X on the
# matrix/sign/screen/display"; "put a tree on the matrix" (an icon) is left to the model.
_SIGN_VERB_RE = re.compile(r"\b(?:write|type|scroll|spell|say)\s+", re.I)
_SIGN_TAIL_RE = re.compile(
    r"""["'“”‘’]?(?P<text>[^"“”]+?)["'“”‘’]?\s+on\s+(?:the\s+|your\s+)?(?:led\s+)?"""
    r"""(?:matrix|sign|screen|display)\b(?P<rest>.*)$""", re.I | re.S)


def sign_request(command):
    """-> (text, starts_command) for 'write X on the LED matrix' in a command, else None."""
    for v in _SIGN_VERB_RE.finditer(command):
        m = _SIGN_TAIL_RE.match(command, v.end())
        if not m:
            continue
        text = m.group("text").strip()
        if re.search(r"\b(?:and|then)\b|,", text, re.I):
            continue                     # spans two clauses: not a clean "write X on the matrix"
        if not text or len(text) > 40 or not PRINTABLE_RE.match(text):
            return None
        return text, command[:v.start()].strip() == ""
    return None


def ensure_sign_text(command, plan):
    """Add the sign step the LLM forgot. -> (plan, added: bool). plan must already be validated."""
    steps = plan["steps"]
    if any(s["skill"] in ("sign_text", "sign_icon") for s in steps):
        return plan, False
    req = sign_request(command)
    if not req or len(steps) >= S.MAX_STEPS:
        return plan, False
    text, first = req
    speed = "slow" if re.search(r"\bslow(?:ly)?\b", command, re.I) else (
        "fast" if re.search(r"\b(?:fast|quick(?:ly)?)\b", command, re.I) else "med")
    step = {"skill": "sign_text", "args": {"text": text, "speed": speed}}
    if first:
        at = 0                           # "write X on the matrix and then ..." -> sign first
    else:
        at = len(steps)                  # "... and write X on the matrix" -> before the final replies
        while at > 0 and steps[at - 1]["skill"] == "mqtt_reply":
            at -= 1
    return validate({"steps": steps[:at] + [step] + steps[at:]}), True


def parse_llm_json(text):
    """Pull the first {...} object out of free-form model output (Stage 2, no grammar)."""
    t = text.strip()
    t = re.sub(r"^```(?:json)?|```$", "", t, flags=re.M).strip()
    start = t.find("{")
    if start < 0:
        raise PlanError("model output has no JSON object")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(t)):
        ch = t[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(t[start:i + 1])
                except ValueError as e:
                    raise PlanError(f"model output is not valid JSON: {e}")
    raise PlanError("model output JSON is cut off")


# --- Grammar ------------------------------------------------------------------

def _lit(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _q(s):          # a JSON string literal as a GBNF literal, e.g. "\"red\""
    return _lit(json.dumps(s))


def _int_rule(lo, hi):
    # Small ranges are spelled out. Wide ones (duration 0-60, angle 0-120) are any 1-3 digit number
    # ON PURPOSE: "move your arm to 300 degrees" then gets an explained refusal from the validator
    # ("angle 300 outside 0-120"). Spelling out 0-120 was tried (2026-12-07): the model then picked an
    # allowed angle and moved instead of refusing, and one command looped (MEASUREMENTS.md).
    if hi - lo <= 20:
        return "(" + " | ".join(f'"{v}"' for v in range(hi, lo - 1, -1)) + ")"
    return "[0-9] | [1-9] [0-9] | [1-9] [0-9] [0-9]"


def grammar():
    """GBNF for llama.cpp: only plans whose skills and arg types are valid can be generated."""
    rules = {
        "ws": "[ \\t\\n]{0,8}",
        "char": "[ !#-[\\x5D-~]",
        "save": 'ws "," ws "\\"save_as\\"" ws ":" ws "\\"" [a-z] [a-z_]{0,15} "\\""',
        "topic": '"\\"" [A-Za-z0-9_/-]{1,64} "\\""',
    }
    alts = []
    for skill, sk in SKILLS.items():
        parts = []
        for name, (kind, extra, _) in sk["args"].items():
            if kind == "str":
                rname = f"str{extra}"
                rules[rname] = f'"\\"" char{{1,{extra}}} "\\""'
                val = rname
            elif kind == "enum":
                val = "(" + " | ".join(_q(v) for v in extra) + ")"
            elif kind == "int":
                rname = f"int-{extra[0]}-{extra[1]}"
                rules[rname] = _int_rule(*extra)
                val = rname
            elif kind == "colors":
                rules["color"] = "(" + " | ".join(_q(c) for c in COLORS) + ")"
                val = f'"[" ws color (ws "," ws color){{0,{extra - 1}}} ws "]"'
            elif kind == "topic":
                val = "topic"
            parts.append(f'{_q(name)} ws ":" ws {val}')
        args = ' ws "," ws '.join(parts)
        body = f'"{{" ws {args} ws "}}"' if parts else '"{" ws "}"'
        rname = "s-" + skill.replace("_", "-")
        rules[rname] = (f'"{{" ws "\\"skill\\"" ws ":" ws {_q(skill)} ws "," ws '
                        f'"\\"args\\"" ws ":" ws {body} save? ws "}}"')
        alts.append(rname)
    rules["step"] = " | ".join(alts)
    rules["root"] = (f'"{{" ws "\\"steps\\"" ws ":" ws "[" ws '
                     f'(step (ws "," ws step){{0,{S.MAX_STEPS - 1}}})? ws "]" ws "}}"')
    order = ["root", "step"] + [r for r in rules if r not in ("root", "step")]
    return "\n".join(f"{r} ::= {rules[r]}" for r in order) + "\n"


# --- Executor -----------------------------------------------------------------

class Cancelled(Exception):
    pass


VAR_RE = re.compile(r"\{([a-z_]{1,16})\}")


def fmt(v):
    return f"{v:.1f}" if isinstance(v, float) else str(v)


def fill(msg, vars_, builtin=None):
    """{name} -> a result from an earlier step, else a live value (builtin(name)), else left as is.
    The live fallback means a reply is right even when a small model forgot the read step."""
    def sub(m):
        v = vars_.get(m.group(1))
        if v is None and builtin:
            v = builtin(m.group(1))
        return m.group(0) if v is None else fmt(v)
    return VAR_RE.sub(sub, msg)


class Executor:
    """Runs a validated plan step by step. `skills` maps skill name -> fn(ctx, args) -> result.

    ctx must provide: cancel (threading.Event), publish(topic, msg), on_step(i, n, skill).
    """

    def __init__(self, skills, ctx):
        self.skills, self.ctx = skills, ctx

    def run(self, plan, task="command"):
        steps = plan["steps"]
        vars_, results = {}, []
        deadline = time.monotonic() + S.PLAN_TIMEOUT_S
        replied = False
        pending = []                      # names read but not yet sent in a reply
        for i, st in enumerate(steps, 1):
            if self.ctx.cancel.is_set():
                raise Cancelled(f"stopped at step {i}/{len(steps)}")
            if time.monotonic() > deadline:
                raise TimeoutError(f"plan took longer than {S.PLAN_TIMEOUT_S} s")
            self.ctx.on_step(i, len(steps), st["skill"])
            args = dict(st["args"])
            if st["skill"] == "mqtt_reply":
                msg = args["msg"]
                # Values read since the last reply that this reply doesn't mention: add them, so
                # "read tilt -> reply 'I am done'" still tells the user the tilt.
                unsent = [k for k in pending if "{" + k + "}" not in msg]
                args["msg"] = fill(msg, vars_, getattr(self.ctx, "builtin", None))
                if unsent and not VAR_RE.search(msg):
                    args["msg"] += " (" + ", ".join(f"{k} = {fmt(vars_[k])}" for k in unsent) + ")"
                pending = []
                replied = True
            t0 = time.monotonic()
            res = self.skills[st["skill"]](self.ctx, args)
            if time.monotonic() - t0 > S.STEP_TIMEOUT_S:
                raise TimeoutError(f"step {i} {st['skill']} took too long")
            name = st.get("save_as") or default_save_name(st["skill"], st["args"])
            if res is not None:
                if name:
                    vars_[name] = res
                    if st["skill"] != "mqtt_reply" and name not in pending:
                        pending.append(name)
                vars_["value"] = res
            results.append(res)
        if not replied:
            # The plan read something but forgot to send it: send it anyway (small models do this).
            if pending:
                self.ctx.publish(S.REPLY_TOPIC, ", ".join(f"{k} = {fmt(vars_[k])}" for k in pending))
            else:
                self.ctx.publish(S.REPLY_TOPIC, "I am done")
        return results, vars_


def describe_skills():
    """One line per skill for the system prompt."""
    lines = []
    for skill, sk in SKILLS.items():
        args = []
        for name, (kind, extra, default) in sk["args"].items():
            if kind == "enum":
                t = "|".join(extra)
            elif kind == "int":
                t = f"{extra[0]}-{extra[1]}"
            elif kind == "str":
                t = f"text<={extra}"
            elif kind == "colors":
                t = "list of " + "|".join(COLORS)
            else:
                t = "topic"
            args.append(f"{name}: {t}")
        ret = sk.get("returns")
        ret = f" -> saves {{{'yaw/pitch/roll/tilt/accel' if ret == '<field>' else ret}}}" if ret else ""
        lines.append(f"- {skill}({', '.join(args)}): {sk['doc']}{ret}")
    return "\n".join(lines)
