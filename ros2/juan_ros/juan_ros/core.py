"""The ROS 2 port's core, without ROS: builds Juan's robot object exactly as the dashboard does (robot/dashboard.py
main: real, fake or simulated hardware), reads it for ROS messages, and runs its actions. The robot's own code
(robot/: servo buses, IMU, safety rules, the 50 Hz walking-policy loop, gestures, voice) is imported unchanged; the
nodes only change how it is reached and which process owns the camera.

Unit-tested without ROS (test/test_core.py) on the fake robot.
"""
import json
import math
import os
import sys
import threading
import time
from pathlib import Path


def add_repo(repo=None):
    """Make the repository's `robot` package importable: `repo`, $JUAN_REPO, or the repository this file is in."""
    for path in (repo, os.environ.get("JUAN_REPO"), str(Path(__file__).resolve().parents[3])):
        if path and (Path(path) / "robot" / "body.py").exists():
            if path not in sys.path:
                sys.path.insert(0, path)
            return path
    raise RuntimeError("can't find the juan_learns_to_walk repository: set the repo parameter or $JUAN_REPO")


def build_robot(hardware="real", physics="measured", seed=0, camera=None):
    """The robot object (robot.body.Robot) on `hardware` real / fake / sim, as `python -m robot.dashboard` builds it
    (the fake and simulated robots keep their own calibration and logs under robot/logs/). `camera`: a camera object
    to use instead of the hardware's own (RemoteCamera: the camera runs in its own node)."""
    from types import SimpleNamespace

    from robot import dashboard
    from robot.body import Robot, real_hardware
    here = dashboard.HERE
    if hardware == "sim":
        from robot import sim
        log_dir = os.path.join(here, "logs", "sim")
        os.makedirs(log_dir, exist_ok=True)
        cal = os.path.join(log_dir, "calibration.json")
        hw = sim.hardware(cal, physics, seed)
    elif hardware == "fake":
        from robot import fake
        log_dir = os.path.join(here, "logs", "fake")
        os.makedirs(log_dir, exist_ok=True)
        cal = os.path.join(log_dir, "calibration.json")
        hw = fake.hardware(cal)
    elif hardware == "real":
        log_dir, cal, hw = None, None, real_hardware()
    else:
        raise ValueError(f"hardware must be real, fake or sim, not {hardware!r}")
    if camera is not None:
        hw = SimpleNamespace(**{**vars(hw), "Camera": lambda: camera})
    robot = Robot(hw, cal) if cal else Robot(hw)
    if log_dir:
        robot.walker.log_dir = log_dir
    return robot


def run_action(robot, name, params=None):
    """One dashboard action (robot/actions.py) by name: (ok, result dict or error message). Counts as a sign of
    life for the walker, as on the page."""
    from robot import actions
    robot.walker.heartbeat()
    code, reply = actions.run(robot, name, params or {})
    err = reply.get("error") if isinstance(reply, dict) else None
    return code == 200 and not err, (err or reply)


def joint_state(robot):
    """(names, positions rad) of the joints with a reading, from robot.state(fast=True)."""
    from robot.joints import NAMES
    s = robot.state(fast=True)["joints"]
    names, pos = [], []
    for n in NAMES:
        j = s.get(n) or {}
        if j.get("deg") is None:
            continue
        names.append(n)
        pos.append(math.radians(j["deg"]))
    return names, pos


def imu_reading(robot):
    """The IMU's latest {gravity, gyro, yaw, t}, or None without a fresh one (< 0.5 s)."""
    st = getattr(robot, "imu", None) and robot.imu.state
    if not st or time.time() - st.get("t", 0.0) > 0.5:
        return None
    return st


def diagnostics(robot):
    """[(name, level 0 ok / 1 warn / 2 error, message, {key: value})] for diagnostic_msgs: servos, IMU, Pi, walker."""
    from robot.body import PI_TEMP_LIMIT, SERVO_TEMP_LIMIT
    s = robot.state()
    out = []
    for n, j in s["joints"].items():
        temp, found, locked = j.get("temp"), j.get("found"), j.get("locked")
        level = 2 if not found or locked else 1 if temp is not None and temp >= SERVO_TEMP_LIMIT - 5 else 0
        msg = "not found" if not found else "locked (too hot)" if locked else "ok"
        out.append((f"juan/servo/{n}", level, msg, {"temp_c": temp, "vin_v": j.get("vin"), "torque": j.get("torque"),
                                                    "id": j.get("id")}))
    imu_ok = s.get("imu") is not None and not s.get("imu_error")
    out.append(("juan/imu", 0 if imu_ok else 2, "ok" if imu_ok else str(s.get("imu_error") or "no reading"),
                {k: v for k, v in (s.get("imu_stats") or {}).items() if not isinstance(v, (list, dict))}))
    pi = s.get("pi") or {}
    t = pi.get("temp")
    out.append(("juan/pi", 2 if s.get("pi_hot") else 1 if t is not None and t >= PI_TEMP_LIMIT - 5 else 0,
                "too hot: servos relaxed" if s.get("pi_hot") else "ok",
                {k: v for k, v in pi.items() if not isinstance(v, (list, dict))}))
    w = s.get("walker") or {}
    out.append(("juan/walker", 0, str(w.get("status")), {k: w.get(k) for k in ("running", "policy", "phase", "link_s")}))
    return out


def status_json(robot):
    """The fast-changing state as one JSON string (/juan/status): mode, message, walker, gesture, alerts."""
    s = robot.state(fast=True)
    w = s.get("walker") or {}
    return json.dumps({"mode": s.get("mode"), "message": s.get("message"), "gesture": s.get("gesture"),
                       "hot": s.get("hot"), "pi_hot": s.get("pi_hot"),
                       "walker": {k: w.get(k) for k in ("running", "status", "policy", "command", "command_source",
                                                        "steer_owner", "phase", "link_s", "default", "policies")}},
                      default=str)


class CmdVelGate:
    """/cmd_vel to the walker: clamped and eased (convert.CommandLimiter), a zero command once after `timeout` s of
    silence, and nothing at all while idle, so the web page or the follower can steer when ROS isn't."""

    def __init__(self, limiter, timeout=0.5):
        self.limiter, self.timeout = limiter, timeout
        self.wanted, self.last, self.idle_sent = (0.0, 0.0, 0.0), None, True

    def command(self, vx, vy, wz):
        self.wanted, self.last = (vx, vy, wz), time.monotonic()

    def tick(self, dt, running):
        """The command to send now, or None to send nothing."""
        if self.last is None or time.monotonic() - self.last > self.timeout:
            self.wanted = (0.0, 0.0, 0.0)
        cmd = self.limiter(*self.wanted, dt)
        if not running:
            self.limiter.vx = 0.0
            return None
        idle = cmd == (0.0, 0.0, 0.0)
        if idle and self.idle_sent:
            return None
        self.idle_sent = idle
        return cmd


class RemoteCamera:
    """robot.camera.Camera's interface, fed with JPEG frames from the camera node (push()), so the camera hardware
    runs in its own process while the dashboard's video, face greeting and following keep working unchanged."""

    available = True

    def __init__(self, stale_s=2.0):
        self.error = "waiting for the camera node"
        self.stabilizer, self.stabilization_error, self.corrected = None, None, False
        self.stale_s = stale_s
        self._frame, self._t = None, 0.0
        self._new = threading.Condition()

    def configure_stabilization(self, imu, path=None):
        pass   # (stabilization stays with the camera node's own camera, if configured there)

    def push(self, jpeg):
        with self._new:
            self._frame, self._t, self.error = bytes(jpeg), time.monotonic(), None
            self._new.notify_all()

    def stream(self, stabilized=False):
        """JPEG frames as they arrive; ends when the camera node goes quiet for stale_s."""
        seen = [None]
        while True:
            with self._new:
                self._new.wait_for(lambda: self._frame is not seen[0], timeout=self.stale_s)
                if self._frame is seen[0] or time.monotonic() - self._t > self.stale_s:
                    self.error = "no frames from the camera node"
                    return
                seen[0] = frame = self._frame
            yield frame


class RemoteVoice:
    """robot.sound.Voice's interface, sending every request to the voice node (send(json_text)) so the speaker runs
    in its own process; state() is the voice node's latest report (update()). Requests are JSON: {"kind": "emotion" |
    "file" | "tts" | "chords" | "samples" | "volume", "what": ...}; samples go as base64 16-bit PCM at 16 kHz."""

    def __init__(self, send, stale_s=5.0):
        self._send, self.stale_s = send, stale_s
        self._state, self._t = {}, 0.0
        self._volume = 0.7

    def _put(self, kind, what):
        self._send(json.dumps({"kind": kind, "what": what}))

    def say(self, emotion):
        self._put("emotion", emotion)

    def play_file(self, name):
        self._put("file", name)

    def speak(self, text):
        self._put("tts", text[:200])

    def speak_chords(self, text, translate=False):
        self._put("chords", text[:200])
        if translate:
            self.speak(text)

    def play_samples(self, samples, rate=16000):
        import base64

        import numpy as np
        pcm = (np.clip(np.asarray(samples, dtype=np.float64), -1.0, 1.0) * 32767).astype("<i2").tobytes()
        self._send(json.dumps({"kind": "samples", "what": base64.b64encode(pcm).decode(), "rate": rate}))

    @property
    def volume(self):
        return self._state.get("volume", self._volume)

    @volume.setter
    def volume(self, v):
        self._volume = float(v)
        self._put("volume", self._volume)

    def update(self, state_json):
        try:
            self._state, self._t = json.loads(state_json), time.monotonic()
        except ValueError:
            pass

    def files(self):
        return self._state.get("files", [])

    def state(self):
        if time.monotonic() - self._t > self.stale_s:
            from robot.sound import EMOTIONS
            return {"backend": None, "tts": None, "volume": self._volume, "error": "no voice node", "playing": None,
                    "files": [], "emotions": list(EMOTIONS)}
        return dict(self._state)

    @property
    def error(self):
        return self.state().get("error")

    @property
    def playing(self):
        return self.state().get("playing")

    @property
    def backend(self):
        return self.state().get("backend")


def play_request(voice, request):
    """Carry out one RemoteVoice request (JSON text) on a real robot.sound.Voice. Returns None, or what was wrong."""
    try:
        r = json.loads(request)
        kind, what = r["kind"], r["what"]
    except (ValueError, KeyError, TypeError) as e:
        return f"bad voice request: {e}"
    if kind == "emotion":
        voice.say(what)
    elif kind == "file":
        voice.play_file(what)
    elif kind == "tts":
        voice.speak(what)
    elif kind == "chords":
        voice.speak_chords(what)
    elif kind == "volume":
        voice.volume = max(0.0, min(1.0, float(what)))
    elif kind == "samples":
        import base64

        import numpy as np
        samples = np.frombuffer(base64.b64decode(what), dtype="<i2").astype(np.float64) / 32767
        voice.play_samples(samples, r.get("rate", 16000))
    else:
        return f"unknown voice request {kind!r}"
    return None


def use_remote_voice(robot, voice):
    """Swap the robot's voice for `voice` (a RemoteVoice) where it is held: the personality (which the actions, the
    gestures, greeting and voice commands all reach through) and the microphone test. The robot's own Voice object is
    left idle: it plays only what is queued on it, and nothing is any more."""
    robot.personality.voice = voice
    if getattr(robot.personality, "mic", None) is not None:
        robot.personality.mic.voice = voice
