"""Juan's joints on the real robot, in the simulator's conventions, and the saved calibration.

Angles are the simulator's (biped_rl/robots/juan.py): degrees, legs straight = 0, signs:
    hip roll    + = left leg outward, right leg inward
    hip pitch   + = leg swings back
    knee        + = the knee bends (shin swings back)
    ankle       + = toes down
A servo reports counts, 0-1000 over 240 deg. Per joint, the calibration stores the count at angle 0
(legs straight), the sign (which way the counts grow), and the physical limits found on the robot:
    counts = zero + sign * angle * COUNTS_PER_DEG
"""
import json
import os
from dataclasses import asdict, dataclass

COUNTS_PER_DEG = 1000 / 240

# name, servo ID, simulator joint range (deg), home pose (deg), what + means.
# Ranges and home must match juan/rl_robot.xml (checked by scripts/check_robot_joints.py).
JOINTS = (
    ("left_hip_roll", 1, -26.0, 19.0, 0.0, "leg outward"),
    ("left_hip_pitch", 2, -112.0, 104.0, -22.92, "leg back"),
    ("left_knee", 3, -106.0, 110.0, 45.84, "knee bends"),
    ("left_ankle", 4, -78.0, 79.0, -22.92, "toes down"),
    ("right_hip_roll", 5, -19.0, 26.0, 0.0, "leg inward"),
    ("right_hip_pitch", 6, -112.0, 104.0, -22.92, "leg back"),
    ("right_knee", 7, -106.0, 110.0, 45.84, "knee bends"),
    ("right_ankle", 8, -78.0, 79.0, -22.92, "toes down"),
)
NAMES = tuple(j[0] for j in JOINTS)
BY_NAME = {j[0]: j for j in JOINTS}
BY_ID = {j[1]: j for j in JOINTS}
HOME = {j[0]: j[4] for j in JOINTS}
STRAIGHT = {j[0]: 0.0 for j in JOINTS}
# Where the robot stands still (dashboard Home, end of boot, start of shutdown): the pose the walking policy settles
# into on a stand command, not HOME. HOME (the simulator's, which policies act around) leaves the centre of mass ~4
# deg from tipping backward, and Juan sat back on his heels there (Dec 14 2026); the walker dropped into this pose
# as soon as it started. Measured in simulation: juan_v7_49_straight, fitted servos, 6 starts, stand command,
# joint angles averaged over 1 s after 2 s, left and right averaged (hip roll: legs ~9 deg outward); ankles then
# 0.5 deg further toes-up. Held still (no policy) on the nominal sim robot it stands with the torso's centre of mass
# up to 8 mm behind the model's or 4 mm ahead (HOME: 3 mm behind, 12 ahead). The window is narrow: each 0.5 deg of
# ankle moves it ~4 mm. Still sitting back on the robot: ankles -0.5 deg at a time; tipping forward: +0.5.
STAND = {n: {"hip_roll": 9.0, "hip_pitch": -26.5, "knee": 59.5, "ankle": -33.0}[n.split("_", 1)[1]] for n in NAMES}
STAND.update(right_hip_roll=-9.0)  # + = leg inward on the right
# The shutdown squat: knees 100 deg, hip and ankle -50 (feet stay flat, as the home crouch). In simulation it
# lowers the centre of mass from 23 to 19 cm at ~0.15-0.2x stall torque; relaxed there, the robot still tips
# over (peak body contact 3.3x body weight, vs 4.2x relaxing at home): hold or harness it.
SQUAT = {n: {"hip_roll": 0.0, "hip_pitch": -50.0, "knee": 100.0, "ankle": -50.0}[n.split("_", 1)[1]] for n in NAMES}

CAL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration.json")


@dataclass
class JointCal:
    zero: int = 500        # counts at angle 0 (legs straight)
    sign: int = 1          # +1: counts grow with the angle, -1: they shrink
    lo: int = None         # physical limits, in counts (None = not set yet)
    hi: int = None

    def counts(self, deg):
        return self.zero + self.sign * deg * COUNTS_PER_DEG

    def degrees(self, counts):
        return (counts - self.zero) * self.sign / COUNTS_PER_DEG

    def limits_deg(self, name):
        """Allowed range in degrees: the physical limits if set, else the simulator's range."""
        sim_lo, sim_hi = BY_NAME[name][2:4]
        if self.lo is None or self.hi is None:
            return sim_lo, sim_hi
        a, b = self.degrees(self.lo), self.degrees(self.hi)
        return min(a, b), max(a, b)

    def clamp_counts(self, name, deg):
        """Target counts for an angle, clamped to the allowed range and to 0-1000."""
        lo, hi = self.limits_deg(name)
        return int(round(min(1000, max(0, self.counts(min(hi, max(lo, deg)))))))


@dataclass
class Calibration:
    joints: dict = None    # name -> JointCal
    zero_set: bool = False
    imu_bus: int = 1       # I2C bus number (1 = header pins 3/5; i2c-gpio overlays add others)
    imu_axes: tuple = ("x", "y", "z")  # sensor axis giving the torso's x (forward), y (left), z (up)
    imu_level: tuple = (0.0, 0.0)      # roll, pitch (deg) read when the torso stood level
    # (lean right, lean forward) in deg added to the tilt the walking policy sees (not the dashboard or the
    # fall check): a deliberate IMU mounting offset, e.g. to reproduce one a policy walked well with. 0 = off.
    imu_offset: tuple = (0.0, 0.0)

    def __post_init__(self):
        joints = self.joints or {}
        self.joints = {n: JointCal(**joints[n]) if isinstance(joints.get(n), dict) else joints.get(n, JointCal())
                       for n in NAMES}

    def save(self, path=CAL_FILE):
        data = asdict(self)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f, indent=1)
        os.replace(tmp, path)  # never leave a half-written file

    @classmethod
    def load(cls, path=CAL_FILE):
        try:
            with open(path) as f:
                data = json.load(f)
        except (OSError, ValueError):
            return cls()
        data["imu_axes"] = tuple(data.get("imu_axes", ("x", "y", "z")))
        data["imu_level"] = tuple(data.get("imu_level", (0.0, 0.0)))
        data["imu_offset"] = tuple(data.get("imu_offset", (0.0, 0.0)))
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
