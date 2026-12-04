"""core.py on the fake robot (robot/fake.py), without ROS: the robot is built as the dashboard builds it, its state
converts, its actions run, /cmd_vel reaches the walker, and camera frames pass through RemoteCamera."""
import json
import math
import threading
import time

import pytest
from juan_ros import core
from juan_ros.convert import CommandLimiter

core.add_repo()


@pytest.fixture(scope="module")
def robot():
    r = core.build_robot("fake", camera=core.RemoteCamera())
    for _ in range(50):                                    # the fake buses' first reads
        if len(core.joint_state(r)[0]) == 8:
            break
        time.sleep(0.05)
    yield r
    r.relax()


def test_joint_state_and_imu(robot):
    names, pos = core.joint_state(robot)
    assert names[0] == "left_hip_roll" and len(names) == 8 and all(abs(p) < math.pi for p in pos)
    assert core.imu_reading(robot)["gravity"][2] < -0.9


def test_diagnostics_cover_servos_imu_pi_walker(robot):
    d = {name: (level, msg) for name, level, msg, _ in core.diagnostics(robot)}
    assert len([n for n in d if n.startswith("juan/servo/")]) == 8
    assert d["juan/imu"][0] == 0 and "juan/pi" in d and "juan/walker" in d


def test_status_is_json(robot):
    s = json.loads(core.status_json(robot))
    assert s["walker"]["running"] is False and s["mode"]


def test_actions_run_as_on_the_dashboard(robot):
    assert core.run_action(robot, "heartbeat")[0] is True
    ok, err = core.run_action(robot, "policy/cmd", {"vx": 0.1})
    assert not ok and "not running" in err
    ok, err = core.run_action(robot, "no_such_action")
    assert not ok


def test_walking_from_cmd_vel(robot):
    name = robot.state()["walker"]["default"]
    ok, err = core.run_action(robot, "boot")
    assert ok, err
    for _ in range(100):                                   # boot: straight legs, then home (~4.5 s on the fake robot)
        if robot.state()["mode"] in ("idle", "home", "hold"):
            break
        time.sleep(0.1)
    ok, err = core.run_action(robot, "policy/start", {"name": name})
    assert ok, err
    try:
        gate = core.CmdVelGate(CommandLimiter(accel=10.0), timeout=0.5)
        gate.command(0.2, 0.0, 0.3)
        cmd = gate.tick(0.1, robot.walker.running)
        assert cmd == pytest.approx((0.2, 0.0, 0.3))
        assert robot.walker.set_command(*cmd, source="ros") is None
        assert robot.state(fast=True)["walker"]["command_source"] == "ros"
    finally:
        core.run_action(robot, "policy/stop", {"why": "test"})


def test_cmd_vel_gate_times_out_and_stays_quiet():
    gate = core.CmdVelGate(CommandLimiter(accel=10.0, decel=10.0), timeout=0.05)
    assert gate.tick(0.1, True) is None                    # never commanded: nothing sent
    gate.command(0.2, 0, 0)
    assert gate.tick(0.1, True)[0] == pytest.approx(0.2)
    time.sleep(0.08)
    assert gate.tick(0.1, True) == (0.0, 0.0, 0.0)          # silence: one zero command...
    assert gate.tick(0.1, True) is None                     # ...then quiet, so the page can steer
    gate.command(0.2, 0, 0)
    assert gate.tick(0.1, False) is None                    # walker not running: nothing


def test_remote_camera_passes_frames_and_ends_when_quiet():
    cam = core.RemoteCamera(stale_s=0.3)
    got = []

    def read():
        for f in cam.stream():
            got.append(f)

    t = threading.Thread(target=read)
    t.start()
    for i in range(3):
        time.sleep(0.05)
        cam.push(b"jpeg%d" % i)
    t.join(timeout=2.0)
    assert got == [b"jpeg0", b"jpeg1", b"jpeg2"] and not t.is_alive()
    assert cam.error == "no frames from the camera node"


class RecordingVoice:
    """robot.sound.Voice's interface, recording what it was asked to play."""

    def __init__(self):
        self.calls, self.volume = [], 0.7

    def __getattr__(self, name):
        if name in ("say", "play_file", "speak", "speak_chords", "play_samples"):
            return lambda *a, **k: self.calls.append((name, *a))
        raise AttributeError(name)


def test_remote_voice_requests_play_on_a_real_voice():
    import numpy as np
    sent = []
    remote = core.RemoteVoice(sent.append)
    remote.say("happy")
    remote.speak("hello there")
    remote.speak_chords("hi", translate=True)
    remote.play_file("beep.wav")
    remote.play_samples(np.array([0.0, 0.5, -0.5]))
    remote.volume = 0.3
    voice = RecordingVoice()
    assert all(core.play_request(voice, s) is None for s in sent)
    names = [c[0] for c in voice.calls]
    assert names == ["say", "speak", "speak_chords", "speak", "play_file", "play_samples"]
    assert voice.calls[-1][1] == pytest.approx([0.0, 0.5, -0.5], abs=1e-4) and voice.volume == 0.3
    assert core.play_request(voice, "not json") and core.play_request(voice, '{"kind": "dance", "what": 1}')


def test_remote_voice_reports_the_voice_node_or_its_absence():
    remote = core.RemoteVoice(lambda s: None, stale_s=0.1)
    assert remote.state()["error"] == "no voice node" and "happy" in remote.state()["emotions"]
    remote.update(json.dumps({"backend": "aplay", "error": None, "playing": "happy", "emotions": ["happy"], "files": []}))
    assert remote.backend == "aplay" and remote.playing == "happy" and remote.error is None
    time.sleep(0.15)
    assert remote.error == "no voice node"


def test_dashboard_voice_actions_go_through_the_remote_voice(robot):
    sent = []
    remote = core.RemoteVoice(sent.append)
    remote.update(json.dumps({"emotions": ["happy", "ok"], "files": [], "error": None}))
    own = robot.personality.voice
    core.use_remote_voice(robot, remote)
    try:
        assert core.run_action(robot, "say", {"text": "hello"})[0]
        assert core.run_action(robot, "sound", {"emotion": "happy"})[0]
        assert core.run_action(robot, "volume", {"v": 0.4})[0]
        kinds = [json.loads(s)["kind"] for s in sent]
        assert kinds == ["tts", "emotion", "volume"]
    finally:
        core.use_remote_voice(robot, own)
