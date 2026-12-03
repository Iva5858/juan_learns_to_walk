"""Reference gait: a walk engine for Juan, joint angles from the command and the env's gait clock, for the policy
to imitate (RewardWeights.ref_joints). The approach of Disney's BD-X and Open Duck Mini: a planned gait gives every
command a motion to follow, so learning starts from stepping instead of from standing still, the local optimum
that ended every earlier from-scratch run on Juan (v8, v9, v10; docs/training.md). The policy keeps full
control: the reward pays for being near the reference, and command tracking and the penalties stay as they are.

Each foot, in its hip's frame (x forward, z up, y left), over its own leg phase p (the env's gait clock: the left
leg swings for p in [0, swing_ratio), the right half a cycle later):
  * stance: the foot slides back from +D/2 to -D/2 at the body's commanded speed (D = speed x stance time), flat
    on the floor at the home height;
  * swing: it returns to +D/2 on a smooth (cosine) path, lifted by swing_lift at mid-swing (sin bump).
Forward and sideways speed set D along x and y; turning (Juan has no hip yaw) makes the outer leg's stride longer
and the inner one's shorter. Sideways steps use hip roll (foot y per rad of roll: the roll axis is
ROLL_TO_ANKLE above the ankle). Inverse kinematics gives hip pitch and knee (knee bent forward, as at home); the
ankle keeps the sole parallel to the torso: ankle = -(hip pitch + knee). Standing: the home pose.

Juan's joint signs (biped_rl/robots/juan.py): hip roll + = foot toward the robot's left (either leg), hip pitch
+ = leg back, knee + = bend, ankle + = toes down. Leg lengths measured on biped_v7_mujoco (thigh = shin = 0.100 m,
hip roll axis 0.249 m above the ankle); the same as juan/.
"""
import numpy as np

from biped_rl.tasks.locomotion.mdp import commands

THIGH = SHIN = 0.100        # m: hip pitch -> knee -> ankle
ROLL_TO_ANKLE = 0.249       # m: hip roll axis -> ankle with straight legs
HIP_WIDTH = 0.10            # m between the legs' hip pitch axes (turning by stride length)
MAX_STRIDE = 0.10           # m: a stride longer than this is clipped (|x| <= 5 cm from under the hip)


def fk(q1, q2):
    """Ankle (x forward, z up) from the hip pitch axis for hip pitch q1 (+ = leg back) and knee q2 (+ = bend)."""
    return -THIGH * np.sin(q1) - SHIN * np.sin(q1 + q2), -THIGH * np.cos(q1) - SHIN * np.cos(q1 + q2)


def ik(x, z):
    """Hip pitch and knee that put the ankle at (x, z) from the hip pitch axis, knee bent forward."""
    c = np.clip((x * x + z * z - THIGH ** 2 - SHIN ** 2) / (2 * THIGH * SHIN), -1.0, 1.0)
    q2 = np.arccos(c)
    q1 = np.arctan2(-x, -z) - np.arctan2(SHIN * np.sin(q2), THIGH + SHIN * np.cos(q2))
    return q1, q2


def foot(p, stride, lift, swing_ratio):
    """Foot offset (along the stride, up) at leg phase p in [0, 1): swing for p < swing_ratio, then stance."""
    if p < swing_ratio:
        s = p / swing_ratio
        return -stride / 2 * np.cos(np.pi * s), lift * np.sin(np.pi * s)
    s = (p - swing_ratio) / (1.0 - swing_ratio)
    return stride / 2 * (1.0 - 2.0 * s), 0.0


def pose(phase, vec, period, swing_ratio, lift, home, foot_x=0.0, sway=0.0):
    """The 8 joint angles (left hip roll, hip pitch, knee, ankle, then right) at gait clock `phase` for the command
    vec = (forward, sideways, turn rate) with a gait period [s]. home: the 8 home angles (hip pitch, knee, ankle sum
    to 0), giving the standing height and the foot's place under the hip. foot_x [m]: the feet this far ahead of
    their home place (negative: behind, tipping the body forward); sway [m]: the feet shift sideways by up to this
    much so the body is over the stance foot while the other swings (+ = the body moves over the stance foot)."""
    home = np.asarray(home, dtype=float)
    stance_t = (1.0 - swing_ratio) * period
    out = home.copy()
    for leg, side in enumerate((1.0, -1.0)):             # left (+y), right (-y)
        i = 4 * leg
        x0, z0 = fk(home[i + 1], home[i + 2])
        x0 += foot_x
        vx = vec[0] - side * vec[2] * HIP_WIDTH / 2         # turning left (+): the right leg strides longer
        sx = float(np.clip(vx * stance_t, -MAX_STRIDE, MAX_STRIDE))
        sy = float(np.clip(vec[1] * stance_t, -MAX_STRIDE / 2, MAX_STRIDE / 2))
        p = (phase + 0.5 * leg) % 1.0
        dx, dz = foot(p, sx, lift, swing_ratio)
        dy, _ = foot(p, sy, 0.0, swing_ratio)
        q1, q2 = ik(x0 + dx, z0 + dz)
        out[i + 1], out[i + 2] = q1, q2
        out[i + 3] = home[i + 3] - ((q1 - home[i + 1]) + (q2 - home[i + 2]))   # sole stays as flat as at home
        # sway: the left swing is centred at swing_ratio / 2; the body moves over the right foot then, i.e. both
        # feet shift to the left (+y) under the hips
        y_sway = sway * np.sin(2 * np.pi * (phase - swing_ratio / 2 + 0.25))
        out[i] = home[i] + (dy + y_sway) / ROLL_TO_ANKLE
    return out


def pose_now(env):
    """The reference pose for the env's command at its gait clock now (home when standing)."""
    cmd, c = env.command, env.cfg.command
    if cmd.standing or not np.any(cmd.vec):
        return env.robot.home_joint.copy()
    w = env.cfg.rewards
    return pose(commands.phase(env), cmd.vec, commands.gait_period(env), c.swing_ratio, c.swing_height,
                env.robot.home_joint, w.reference_foot_x, w.reference_sway)
