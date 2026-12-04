"""Turning a language model's answer into a safe, bounded plan for Juan (no ROS imports: unit-tested on its own).

The model is asked (SYSTEM_PROMPT) to answer with JSON only:
    {"say": "short reply to the person", "steps": [step, ...]}
with steps from a fixed menu:
    {"walk": {"vx": m/s, "vy": m/s, "wz": rad/s, "seconds": s}}   forward (+) / back, sideways (+ = left), turn (+ = left)
    {"gesture": "<name>"}                                            one of the robot's gestures
    {"say": "<text>"}                                                speak
    {"stand": seconds}                                               stand still
    {"stop": true}                                                   stop walking and hold
Anything else is dropped; speeds are clamped to the robot's tested ranges, durations and the number of steps are
capped, so a confused or adversarial answer can at worst make the robot walk slowly for a few seconds.
"""
import json
import re

LIMITS = {"vx": (-0.15, 0.3), "vy": (-0.1, 0.1), "wz": (-0.6, 0.6)}
MAX_STEP_S = 8.0
MAX_STEPS = 8
MAX_SAY = 200

SYSTEM_PROMPT = """You drive Juan, a small two-legged walking robot (43 cm tall). Turn the person's request into a short
plan. Answer with ONE JSON object and nothing else:
{{"say": "<a short, friendly reply>", "steps": [<steps>]}}
Steps (use only these):
  {{"walk": {{"vx": <forward m/s, -0.15..0.3>, "vy": <sideways m/s, + left, -0.1..0.1>, "wz": <turn rad/s, + left, -0.6..0.6>, "seconds": <0.5..8>}}}}
  {{"gesture": "<one of: {gestures}>"}}
  {{"say": "<text>"}}
  {{"stand": <seconds>}}
  {{"stop": true}}
Notes: Juan walks forward best at 0.15-0.3 m/s; turning 90 degrees takes about 3 s at 0.5 rad/s; backward and sideways
are slow and less reliable, so prefer turning and walking forward. Keep plans short (at most {max_steps} steps). If the
request is unsafe or impossible, say so and use no steps."""


def system_prompt(gestures):
    return SYSTEM_PROMPT.format(gestures=", ".join(gestures) or "none", max_steps=MAX_STEPS)


def _json_object(text):
    """The first JSON object in the model's text (models sometimes wrap it in prose or code fences)."""
    text = text.strip()
    try:
        return json.loads(text)
    except ValueError:
        pass
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON object in the answer")
    return json.loads(m.group(0))


def _clip(v, lo, hi):
    return float(min(max(float(v), lo), hi))


def parse_plan(text, gestures):
    """(reply, steps, problems) from the model's answer. steps: a list of ("walk", vx, vy, wz, seconds),
    ("gesture", name), ("say", text), ("stand", seconds), ("stop",). problems: what was dropped or changed."""
    problems = []
    try:
        obj = _json_object(text)
    except ValueError as e:
        return "", [], [f"unreadable answer: {e}"]
    if not isinstance(obj, dict):
        return "", [], ["the answer is not a JSON object"]
    reply = str(obj.get("say") or "")[:MAX_SAY]
    raw = obj.get("steps") or []
    if not isinstance(raw, list):
        return reply, [], ["steps is not a list"]
    if len(raw) > MAX_STEPS:
        problems.append(f"{len(raw)} steps: kept the first {MAX_STEPS}")
        raw = raw[:MAX_STEPS]
    steps = []
    for s in raw:
        if not isinstance(s, dict) or len(s) != 1:
            problems.append(f"dropped {s!r}: not one step")
            continue
        kind, arg = next(iter(s.items()))
        try:
            if kind == "walk" and isinstance(arg, dict):
                vals = {k: float(arg.get(k, 0.0)) for k in ("vx", "vy", "wz")}
                clipped = {k: _clip(v, *LIMITS[k]) for k, v in vals.items()}
                if clipped != vals:
                    problems.append(f"walk {vals} clamped to {clipped}")
                seconds = _clip(arg.get("seconds", 2.0), 0.0, MAX_STEP_S)
                steps.append(("walk", clipped["vx"], clipped["vy"], clipped["wz"], seconds))
            elif kind == "gesture" and isinstance(arg, str):
                if arg in gestures:
                    steps.append(("gesture", arg))
                else:
                    problems.append(f"dropped unknown gesture {arg!r}")
            elif kind == "say" and isinstance(arg, str):
                steps.append(("say", arg[:MAX_SAY]))
            elif kind == "stand":
                steps.append(("stand", _clip(arg, 0.0, MAX_STEP_S)))
            elif kind == "stop":
                steps.append(("stop",))
            else:
                problems.append(f"dropped unknown step {kind!r}")
        except (TypeError, ValueError):
            problems.append(f"dropped {s!r}: bad values")
    return reply, steps, problems
