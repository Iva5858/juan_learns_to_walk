"""convert.py: dashboard state -> ROS conventions (no ROS needed)."""
import math

import pytest
from juan_ros.convert import JOINTS, CommandLimiter, imu_orientation, joint_positions, quaternion_rpy, roll_pitch


def test_joint_positions_in_radians_and_order():
    state = {"joints": {n: {"deg": 10.0 * i} for i, n in enumerate(JOINTS)}}
    state["joints"]["left_knee"]["deg"] = None                     # no reading: left out
    names, pos = joint_positions(state)
    assert "left_knee" not in names and len(names) == 7
    assert names[0] == "left_hip_roll" and pos[1] == pytest.approx(math.radians(10.0))


def test_roll_pitch_signs_follow_rep103():
    assert roll_pitch((0, 0, -1)) == pytest.approx((0.0, 0.0))
    a = math.radians(10)
    assert roll_pitch((math.sin(a), 0, -math.cos(a)))[1] == pytest.approx(a)      # nose down: + pitch
    assert roll_pitch((0, -math.sin(a), -math.cos(a)))[0] == pytest.approx(a)     # right side down: + roll


def test_quaternion_matches_axis_rotations():
    x, y, z, w = quaternion_rpy(0, 0, math.pi / 2)
    assert (x, y, z, w) == pytest.approx((0, 0, math.sin(math.pi / 4), math.cos(math.pi / 4)))
    x, y, z, w = quaternion_rpy(0.3, 0, 0)
    assert (x, w) == pytest.approx((math.sin(0.15), math.cos(0.15))) and y == pytest.approx(0) and z == pytest.approx(0)


def test_imu_orientation_needs_a_reading():
    assert imu_orientation({}) is None
    q, gyro = imu_orientation({"imu": {"gravity": [0, 0, -1], "gyro": [0.1, 0, 0], "yaw": 0.0}})
    assert q == pytest.approx((0, 0, 0, 1)) and gyro == (0.1, 0, 0)


def test_limiter_clamps_and_eases_forward_speed():
    lim = CommandLimiter(max_vx=0.4, max_back=0.15, max_vy=0.15, max_wz=0.6, accel=0.3, decel=0.25)
    vx, vy, wz = lim(2.0, 1.0, -5.0, 0.1)
    assert vx == pytest.approx(0.03) and vy == 0.15 and wz == -0.6                  # 0.3 m/s^2 x 0.1 s
    for _ in range(50):
        vx, _, _ = lim(2.0, 0, 0, 0.1)
    assert vx == pytest.approx(0.4)                                                  # capped
    vx, _, _ = lim(0.0, 0, 0, 0.1)
    assert vx == pytest.approx(0.375)                                                # slows at 0.25 m/s^2, not at once
    assert lim(-1.0, 0, 0, 100.0)[0] == pytest.approx(-0.15)                         # backward cap
