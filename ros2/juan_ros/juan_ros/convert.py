"""Pure conversions between Juan's dashboard state and ROS conventions (no ROS imports: unit-tested on their own).

Frames: Juan's torso frame is x forward, y left, z up, the same as ROS REP 103 base_link. The IMU's `gravity` is
the downward unit vector in that frame; `yaw` is the integrated heading [rad]; `gyro` is rad/s in the torso frame.
Joint angles on the dashboard are degrees in the simulator's convention (robot/joints.py).
"""
import math

JOINTS = ("left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
          "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle")


def joint_positions(state):
    """(names, positions in rad) of the joints the dashboard has a reading for, in JOINTS order."""
    names, pos = [], []
    for n in JOINTS:
        j = state.get("joints", {}).get(n) or {}
        if j.get("deg") is not None:
            names.append(n)
            pos.append(math.radians(j["deg"]))
    return names, pos


def roll_pitch(gravity):
    """Roll (+ = leaning right, right side down) and pitch (+ = nose down) [rad] from the downward gravity vector,
    the right-handed rotations about x and y of REP 103."""
    gx, gy, gz = gravity
    return math.atan2(-gy, -gz), math.atan2(gx, math.hypot(gy, gz))


def quaternion_rpy(roll, pitch, yaw):
    """(x, y, z, w) of the rotation yaw (z), then pitch (y), then roll (x)."""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy)


def imu_orientation(state):
    """(quaternion x, y, z, w, angular velocity x, y, z) from the dashboard's IMU, or None without a reading."""
    imu = state.get("imu")
    if not imu or imu.get("gravity") is None:
        return None
    roll, pitch = roll_pitch(imu["gravity"])
    return quaternion_rpy(roll, pitch, imu.get("yaw") or 0.0), tuple(imu.get("gyro") or (0.0, 0.0, 0.0))


class CommandLimiter:
    """Clamps a velocity command to set ranges and eases the forward speed: speeding up and, gently, slowing down
    (the robot falls when stopped dead from fast walking, so the dashboard eases too)."""

    def __init__(self, max_vx=0.4, max_back=0.15, max_vy=0.15, max_wz=0.6, accel=0.3, decel=0.25):
        self.max_vx, self.max_back, self.max_vy, self.max_wz = max_vx, max_back, max_vy, max_wz
        self.accel, self.decel = accel, decel
        self.vx = 0.0

    def __call__(self, vx, vy, wz, dt):
        vx = min(max(vx, -self.max_back), self.max_vx)
        vy = min(max(vy, -self.max_vy), self.max_vy)
        wz = min(max(wz, -self.max_wz), self.max_wz)
        rate = self.accel if abs(vx) > abs(self.vx) else self.decel
        step = rate * max(dt, 0.0)
        self.vx += min(max(vx - self.vx, -step), step)
        return self.vx, vy, wz
