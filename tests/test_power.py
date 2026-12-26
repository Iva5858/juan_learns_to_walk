"""Power off from the page (robot/power.py, the poweroff action) on the fake robot: nothing here powers anything off."""
import shutil
import subprocess
import time

import pytest

from robot import actions, fake, power
from robot.body import Robot


@pytest.fixture
def robot(tmp_path, monkeypatch):
    from robot import body
    monkeypatch.setattr(body, "SHUTDOWN_MS", (50, 100, 20))
    cal = str(tmp_path / "calibration.json")
    r = Robot(fake.hardware(cal), cal)
    r.walker.log_dir = str(tmp_path / "logs")
    (tmp_path / "logs").mkdir()
    time.sleep(0.5)   # the first sensor readings
    return r


def test_log_target(tmp_path):
    assert power.log_target(str(tmp_path / "missing")) is None
    f = tmp_path / "log_target"
    f.write_text("\n")
    assert power.log_target(str(f)) is None
    f.write_text("me@my-mac.local:Projects/juan_learns_to_walk/robot/logs/\n")
    assert power.log_target(str(f)) == "me@my-mac.local:Projects/juan_learns_to_walk/robot/logs/"


@pytest.mark.skipif(shutil.which("rsync") is None, reason="no rsync")
def test_copy_logs_copies_new_files_and_skips_fake_and_sim(tmp_path):
    src, dst = tmp_path / "logs", tmp_path / "mac"
    (src / "fake").mkdir(parents=True)
    (src / "sim").mkdir()
    (src / "walk.npz").write_bytes(b"x")
    (src / "fake" / "f.npz").write_bytes(b"x")
    (src / "sim" / "s.npz").write_bytes(b"x")
    ok, note = power.copy_logs(str(src), str(dst) + "/")
    assert ok, note
    assert (dst / "walk.npz").exists() and not (dst / "fake").exists() and not (dst / "sim").exists()


def test_copy_logs_without_target_or_folder(tmp_path):
    assert power.copy_logs(str(tmp_path), None) == (False, f"logs not copied: no computer set ({power.TARGET_FILE})")
    ok, note = power.copy_logs(str(tmp_path / "nope"), "me@mac:logs/")
    assert not ok and "no folder" in note


def test_copy_logs_unreachable_computer_fails_quietly(tmp_path, monkeypatch):
    def run(cmd, **kw):
        assert "BatchMode=yes" in cmd[cmd.index("-e") + 1]   # never asks for a password
        return subprocess.CompletedProcess(cmd, 255, "", "ssh: Could not resolve hostname my-mac.local\n")
    monkeypatch.setattr(power.subprocess, "run", run)
    ok, note = power.copy_logs(str(tmp_path), "me@my-mac.local:logs/")
    assert not ok and "Could not resolve hostname" in note


def test_poweroff_on_the_fake_robot_only_shuts_down(robot, monkeypatch):
    monkeypatch.setattr(power, "poweroff", lambda *a: pytest.fail("the fake robot must not power anything off"))
    monkeypatch.setattr(power, "copy_logs", lambda *a: pytest.fail("the fake robot's logs are not copied"))
    exited = []
    robot.exit_dashboard = lambda: exited.append(1)
    out = actions.ACTIONS["poweroff"].fn(robot)
    assert out["powering_off"] is False and exited
    assert not any(s["torque"] for s in robot.hw.world.servos.values())


def test_poweroff_on_the_real_robot_copies_then_powers_off(robot, monkeypatch):
    calls = []
    monkeypatch.setattr(actions, "is_real", lambda r: True)
    monkeypatch.setattr(power, "log_target", lambda: "me@mac:logs/")
    monkeypatch.setattr(power, "copy_logs", lambda d, t: calls.append(("copy", d, t)) or (True, "logs copied to me@mac"))
    monkeypatch.setattr(power, "can_poweroff", lambda: None)
    monkeypatch.setattr(power, "poweroff", lambda *a: calls.append(("poweroff",)))
    out = actions.ACTIONS["poweroff"].fn(robot)
    assert calls == [("copy", robot.walker.log_dir, "me@mac:logs/"), ("poweroff",)]
    assert out["powering_off"] and out["copied"]
    assert not any(s["torque"] for s in robot.hw.world.servos.values())   # squatted and relaxed first


def test_poweroff_refused_without_permission_says_so(robot, monkeypatch):
    monkeypatch.setattr(actions, "is_real", lambda r: True)
    monkeypatch.setattr(power, "copy_logs", lambda d, t: (False, "logs not copied: no computer set"))
    monkeypatch.setattr(power, "can_poweroff", lambda: "can't power off without a password: run scripts/pi_autostart.sh")
    monkeypatch.setattr(power, "poweroff", lambda *a: pytest.fail("not allowed"))
    out = actions.ACTIONS["poweroff"].fn(robot)
    assert isinstance(out, str) and "pi_autostart.sh" in out


def test_second_shutdown_with_servos_relaxed_does_not_squat_again(robot, monkeypatch):
    """Power off, then the service stopping calls shutdown again: the robot sitting relaxed is not stood up."""
    robot.shutdown()
    moves = []
    monkeypatch.setattr(robot, "pose", lambda *a, **k: moves.append(a))
    assert robot.shutdown() is None
    assert moves == [] and not any(s["torque"] for s in robot.hw.world.servos.values())


def test_autostart_script_parses():
    subprocess.run(["bash", "-n", "scripts/pi_autostart.sh"], check=True)
