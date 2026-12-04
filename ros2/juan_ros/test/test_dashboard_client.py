"""dashboard_client.py against the real dashboard on stand-in hardware (python -m robot.dashboard --fake), started
from the repository root. Skipped if the repository's robot package isn't there."""
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
from juan_ros.convert import JOINTS, imu_orientation, joint_positions
from juan_ros.dashboard_client import DashboardClient, DashboardError

REPO = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def dashboard():
    if not (REPO / "robot" / "dashboard.py").exists():
        pytest.skip("not inside the juan_learns_to_walk repository")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen([sys.executable, "-m", "robot.dashboard", "--fake", "--port", str(port)], cwd=REPO,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    client = DashboardClient(f"http://127.0.0.1:{port}", timeout=2.0)
    for _ in range(100):
        try:
            client.state()
            break
        except DashboardError:
            time.sleep(0.1)
    yield client
    proc.terminate()
    proc.wait(timeout=10)


def test_state_converts_to_joints_and_imu(dashboard):
    for _ in range(50):                                          # the fake servos' and IMU's first readings
        s = dashboard.state()
        names, pos = joint_positions(s)
        if len(names) == len(JOINTS) and imu_orientation(s) is not None:
            break
        time.sleep(0.1)
    assert names == list(JOINTS) and all(abs(p) < 3.2 for p in pos)
    assert imu_orientation(s) is not None


def test_walk_command_and_errors_come_back(dashboard):
    assert dashboard.act("heartbeat") is None
    assert dashboard.act("policy/cmd", vx=0.1, source="ros") == "policy not running"
    assert dashboard.act("no_such_action")                      # an error message, not an exception
    assert any(a["name"] == "policy/cmd" for a in dashboard.actions())


def test_unreachable_dashboard_raises():
    with pytest.raises(DashboardError):
        DashboardClient("http://127.0.0.1:9", timeout=0.3).state()
