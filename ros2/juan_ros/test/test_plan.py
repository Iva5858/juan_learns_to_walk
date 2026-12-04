"""plan.py: whatever the language model answers, the robot gets a short, bounded plan (no ROS needed)."""
import json

from juan_ros.plan import LIMITS, MAX_STEP_S, MAX_STEPS, parse_plan, system_prompt

GESTURES = ["bow", "nod", "bird"]


def test_a_good_plan_passes_unchanged():
    text = json.dumps({"say": "Okay!", "steps": [{"walk": {"vx": 0.2, "vy": 0, "wz": 0, "seconds": 3}},
                                                 {"gesture": "bow"}, {"say": "hello"}, {"stand": 1}, {"stop": True}]})
    reply, steps, problems = parse_plan(text, GESTURES)
    assert reply == "Okay!" and problems == []
    assert steps == [("walk", 0.2, 0.0, 0.0, 3.0), ("gesture", "bow"), ("say", "hello"), ("stand", 1.0), ("stop",)]


def test_speeds_durations_and_length_are_capped():
    text = json.dumps({"steps": [{"walk": {"vx": 5, "vy": -3, "wz": 9, "seconds": 600}}] * 20})
    _, steps, problems = parse_plan(text, GESTURES)
    assert len(steps) == MAX_STEPS
    assert steps[0] == ("walk", LIMITS["vx"][1], LIMITS["vy"][0], LIMITS["wz"][1], MAX_STEP_S)
    assert any("clamped" in p for p in problems) and any("kept the first" in p for p in problems)


def test_unknown_or_malformed_steps_are_dropped():
    text = json.dumps({"steps": [{"gesture": "backflip"}, {"fly": 1}, "walk", {"walk": {"vx": "fast"}},
                                 {"walk": {"vx": 0.1}, "gesture": "bow"}, {"gesture": "nod"}]})
    _, steps, problems = parse_plan(text, GESTURES)
    assert steps == [("gesture", "nod")] and len(problems) == 5


def test_prose_and_code_fences_around_the_json_are_tolerated():
    text = 'Sure! Here is the plan:\n```json\n{"say": "Turning.", "steps": [{"walk": {"wz": 0.5, "seconds": 3}}]}\n```'
    reply, steps, _ = parse_plan(text, GESTURES)
    assert reply == "Turning." and steps == [("walk", 0.0, 0.0, 0.5, 3.0)]


def test_no_json_means_no_steps():
    reply, steps, problems = parse_plan("I can't do that.", GESTURES)
    assert steps == [] and problems
    assert parse_plan("[1, 2]", GESTURES)[1] == []


def test_the_prompt_lists_the_gestures():
    assert "bow, nod, bird" in system_prompt(GESTURES)
