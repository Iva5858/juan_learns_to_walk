"""Reward terms, one function per term. Each function is named like its weight in RewardWeights
and returns the weighted term: f(env, s, w), where s is the step data the environment measured
(see BipedEnv._measure) and w the weights.

    reward = (alive + tracking * sum(task terms) + free-run terms) * exp(-sum(penalties))  [+ termination]

* tracking: how well the speed command is met (1 = exact). Every task term is multiplied by it,
  so heading, rhythm and foot lift only pay while actually moving at the commanded speed.
* Penalties scale the reward down instead of being subtracted: the reward is never negative
  (falling early never pays) and penalties still bite when things go badly.
"""
import numpy as np

from biped_rl.tasks.locomotion.mdp import commands, curriculums, reference


# --------------------------------------------------------------------- task terms (x tracking)
def tracking_vel(env, s, w):
    """The tracking factor itself, as a reward."""
    return w.tracking_vel


def tracking_lat_yaw(env, s, w):
    """Sideways speed and turn rate as commanded."""
    return w.tracking_lat_yaw * np.exp(-((s.vy - s.cmd[1]) ** 2 + 0.25 * (s.ang_world[2] - s.cmd[2]) ** 2) / 0.02)


def heading(env, s, w):
    """Face the target heading (~13 deg off -> 0.37)."""
    return w.heading * np.exp(-(s.yaw_err ** 2) / 0.05)


def gait_contact(env, s, w):
    """Feet on the ground when the gait clock says stance, in the air when it says swing."""
    return w.gait_contact * np.mean(env.episode.contact == ~s.swing)


def feet_clearance(env, s, w):
    """Swing soles reach swing_height: no shuffling, no toe drag."""
    c = env.cfg.command
    return w.feet_clearance * np.mean(
        s.swing * np.exp(-(((env.episode.clearance - c.swing_height) / (0.5 * c.swing_height)) ** 2)))


def step_length(env, s, w):
    """At each touchdown, how far the foot landed ahead of the other one, in the commanded direction
    (forward or backward), as a fraction of step_length_target; only feet that lifted at least
    lift_height count, so sliding a foot forward is not a step. Long steps need the trailing leg to push
    off behind the body, so this rewards hip extension without prescribing a joint angle."""
    forward = env.command.forward
    if w.step_length == 0 or abs(forward) < 0.05 or not s.new_td.any():
        return 0.0
    reach = np.clip(np.sign(forward) * s.step_at_touchdown[s.new_td], 0.0, w.step_length_target)
    return w.step_length * float(reach.sum()) / w.step_length_target


def feet_air_time(env, s, w):
    """At each touchdown, the share of the gait clock's planned swing the foot was actually lifted
    (sole above lift_height): a foot that taps down early or slides along the floor earns less."""
    if w.feet_air_time == 0 or env.command.standing or not s.new_td.any():
        return 0.0
    planned = env.cfg.command.swing_ratio * commands.gait_period(env)
    used = np.clip(s.air_at_touchdown[s.new_td] / planned, 0.0, 1.0)
    return w.feet_air_time * float(used.sum())


def swing_lift(env, s, w):
    """Each foot the clock says should swing: its sole height, linear from 0 to swing_height (unlike
    feet_clearance's narrow bell, a foot 3 mm up already earns more than one on the floor)."""
    if w.swing_lift == 0 or not s.swing.any():
        return 0.0
    h = env.cfg.command.swing_height
    return w.swing_lift * float(np.mean(s.swing * np.clip(env.episode.clearance / h, 0.0, 1.0)))


def swing_reach(env, s, w):
    """Each lifted swing foot: its speed in the commanded direction, relative to the commanded speed
    (capped at 2x: a swinging foot moves about twice as fast as the body)."""
    forward = env.command.forward
    if w.swing_reach == 0 or abs(forward) < 0.05 or not s.swing.any():
        return 0.0
    heading = env.command.heading_target
    along = s.sole_vel[:, 0] * np.cos(heading) + s.sole_vel[:, 1] * np.sin(heading)
    lifted = env.episode.clearance > w.lift_height
    reach = np.clip(np.sign(forward) * along / abs(forward), 0.0, 2.0)
    return w.swing_reach * float(np.mean(s.swing * lifted * reach))


# --------------------------------------------------------------------- free run (not x tracking)
def net_speed(env, s, w):
    """Speed itself: the centre of mass's net progress along the heading over the last
    net_speed_window_s [m/s], no cap, less net_speed_slip x the feet's sliding speed on the floor over the same
    window (speed from gliding doesn't count). Never negative (the reward stays >= 0)."""
    return w.net_speed * max(s.net_vx - w.net_speed_slip * s.slip_v, 0.0)


def free_air_time(env, s, w):
    """At each touchdown, how long that foot was really lifted beyond free_air_min, up to free_air_cap
    [s], scaled by the net speed up to free_air_speed: steps that carry the body forward, at any cadence
    slower than a shuffle. No gait clock involved."""
    if w.free_air_time == 0 or not s.new_td.any():
        return 0.0
    air = np.clip(s.air_at_touchdown[s.new_td] - w.free_air_min, 0.0, w.free_air_cap - w.free_air_min)
    return w.free_air_time * float(air.sum()) * float(np.clip(s.net_vx / w.free_air_speed, 0.0, 1.0))


def swing_knee(env, s, w):
    """Each foot off the floor: its knee bent (either direction) up to swing_knee_deg, as a fraction, mean of both
    feet, scaled by the net speed up to free_air_speed: a bent swing leg that carries the body forward."""
    if w.swing_knee == 0:
        return 0.0
    bend = np.clip(np.abs(s.q[env.robot.knee_idx]) / np.radians(w.swing_knee_deg), 0.0, 1.0)
    return w.swing_knee * float(np.mean((env.episode.contact == 0) * bend)) * float(np.clip(s.net_vx / w.free_air_speed, 0.0, 1.0))


def ref_joints(env, s, w):
    """Joints near the reference gait (mdp/reference.py) for the current command and gait clock: exp(-sum of the 8
    squared errors / ref_joints_sigma2). Not x tracking: following the stepping pays before the speed is right."""
    if w.ref_joints == 0:
        return 0.0
    return w.ref_joints * float(np.exp(-np.sum((s.q - reference.pose_now(env)) ** 2) / w.ref_joints_sigma2))


def low_speed(env, s, w):
    """humanoid-gym's low_speed, along the commanded direction: -2 moving the wrong way, -1 slower than half the
    command, +1.2 within 0.8-1.2x of it, 0 otherwise; only for commands of at least min_command (0.05 when unset)."""
    if w.low_speed == 0 or env.command.standing:
        return 0.0
    c = np.array(s.cmd[:2], dtype=float)
    speed = float(np.hypot(*c))
    if speed < max(env.cfg.command.min_command, 0.05):
        return 0.0
    along = float(np.dot((s.vx, s.vy), c / speed))
    if along < 0:
        return -2.0 * w.low_speed
    if along < 0.5 * speed:
        return -1.0 * w.low_speed
    if 0.8 * speed <= along <= 1.2 * speed:
        return 1.2 * w.low_speed
    return 0.0


FREE_RUN_TERMS = (net_speed, free_air_time, swing_knee, ref_joints, low_speed)
# Terms about stepping: with reward_mode "sum", off while the command is ~zero (no reward for marching on the spot
# when told to stand or barely move).
STEPPING_TERMS = ("feet_clearance", "step_length", "feet_air_time", "swing_lift", "swing_reach")


TASK_TERMS = (tracking_vel, tracking_lat_yaw, heading, gait_contact, feet_clearance, step_length, feet_air_time,
              swing_lift, swing_reach)


# --------------------------------------------------------------------- penalties
def path_offset(env, s, w):
    """Distance^2 from the commanded path [m^2] (0.02 at 10 cm)."""
    return w.path_offset * min(s.offset ** 2, 1.0)


def orientation(env, s, w):
    """Torso tilt (roll, pitch)."""
    return w.orientation * np.sum(s.grav[:2] ** 2)


def ang_vel_xy(env, s, w):
    """Torso wobble."""
    return w.ang_vel_xy * np.sum(env.data.qvel[3:5] ** 2)


def lin_vel_z(env, s, w):
    """Torso bouncing."""
    return w.lin_vel_z * env.data.qvel[2] ** 2


def base_height(env, s, w):
    """Centre of mass below its home height [m^2]: no crouch-walking."""
    return w.base_height * min(env.com_height() - env.robot.home_height, 0.0) ** 2


def knee_hyperextension(env, s, w):
    """Knee bent backwards [rad]: no bird-legged gait."""
    return w.knee_hyperextension * np.sum(np.maximum(-s.q[env.robot.knee_idx], 0.0))


def hip_roll(env, s, w):
    """Hip roll away from 0 [rad^2], beyond hip_roll_free_deg either way: no splayed, waddling legs."""
    return w.hip_roll * np.sum(np.maximum(np.abs(s.q[env.robot.hip_roll_idx]) - np.radians(w.hip_roll_free_deg), 0.0) ** 2)


def hip_roll_inward(env, s, w):
    """Per rad of inward roll: 0 deg inward is the goal, the joint limit only a margin."""
    robot = env.robot
    return w.hip_roll_inward * np.sum(np.maximum(-robot.roll_out_sign * s.q[robot.hip_roll_idx], 0.0))


def action_rate(env, s, w):
    """First difference of the actions."""
    return w.action_rate * np.mean(((s.action - env.episode.last_action) * env.smoothness_unit) ** 2)


def action_acc(env, s, w):
    """Second difference of the actions (jerk)."""
    ep = env.episode
    return w.action_acc * np.mean(((s.action - 2 * ep.last_action + ep.last_action2) * env.smoothness_unit) ** 2)


def joint_acc(env, s, w):
    """Joint accelerations [rad/s^2]."""
    return w.joint_acc * np.mean(s.qacc ** 2)


def servo_load(env, s, w):
    """(torque / stall)^2: heat and gear wear."""
    return w.servo_load * s.load / env.frame_skip


def servo_saturation(env, s, w):
    """Share of time on the torque-speed limit."""
    return w.servo_saturation * s.saturated / (env.frame_skip * env.nu)


def servo_overload(env, s, w):
    """Torque above 80% of stall, ((|tau| - 0.8 stall) / stall)^2 per joint."""
    return w.servo_overload * s.overload.sum() / env.frame_skip


def backdrive(env, s, w):
    """Joint forced faster than the servo's no-load speed: how hobby-servo gears break."""
    return w.backdrive * s.overspeed.sum() / env.frame_skip


def impact(env, s, w):
    """Foot landing force above impact_threshold x body weight."""
    return w.impact * np.sum(np.clip(s.peak_force / env.robot.weight - w.impact_threshold, 0, 3))


def foot_slip(env, s, w):
    """Sole sliding while loaded or actually touching (<3 mm): catches light-touch dragging, but
    a normal step passing near the floor at lift-off and touch-down is not slip."""
    ep = env.episode
    on_floor = np.maximum(ep.contact, ep.clearance < 0.003)
    return w.foot_slip * np.sum(on_floor * np.sum(s.sole_vel[:, :2] ** 2, axis=1))


def joint_limits(env, s, w):
    """Approaching the mechanical end stops (within 5% of the range)."""
    robot = env.robot
    margin = 0.05 * (robot.joint_hi - robot.joint_lo)
    return w.joint_limits * np.sum(np.clip(robot.joint_lo + margin - s.q, 0, None)
                                   + np.clip(s.q - (robot.joint_hi - margin), 0, None))


def feet_distance(env, s, w):
    """Feet closer than min_feet_distance sideways: legs colliding."""
    return w.feet_distance * max(w.min_feet_distance - s.feet_y, 0.0)


def energy(env, s, w):
    """Mechanical power [W]."""
    return w.energy * s.energy / env.dt


def _stride(env):
    """Steps per full stride: measured from touchdowns if available, else the gait clock's."""
    return env.episode.stride_est or int(round(commands.gait_period(env) / env.dt))


def symmetry(env, s, w):
    """Each leg now vs the other leg half a stride ago (mirrored) [rad^2]: a limp scores > 0."""
    robot, hist = env.robot, env.episode.q_hist
    half = int(round(0.5 * _stride(env)))
    if len(robot.mirror_l) and len(hist) > half:
        past = hist[-1 - half]
        asym = (np.mean((s.q[robot.mirror_l] - robot.mirror_sign * past[robot.mirror_r]) ** 2)
                + np.mean((s.q[robot.mirror_r] - robot.mirror_sign * past[robot.mirror_l]) ** 2))
    else:
        asym = 0.0
    return w.symmetry * asym


def gait_mismatch(env, s, w):
    """Share of feet on or off the ground against the gait clock."""
    return w.gait_mismatch * float(np.mean(env.episode.contact != ~s.swing))


def footstep(env, s, w):
    """Footsteps beyond the gait clock's plan (2 per stride; standing: 0) within the last stride.
    Charging every step instead made walking slower the cheapest way to take fewer steps."""
    steps = int(round(commands.gait_period(env) / env.dt))
    recent = sum(list(env.episode.td_hist)[-steps:])
    allowed = 0.0 if env.command.standing else 2.0
    return w.footstep * min(s.touchdowns, max(recent - allowed, 0.0))


def double_support(env, s, w):
    """Both feet carrying weight while the gait clock says one of them should be in the air."""
    if w.double_support == 0 or env.command.standing:
        return 0.0
    return w.double_support * float(env.episode.contact.sum() == 2 and s.swing.any())


def reversals(env, s, w):
    """Servo direction reversals (gear backlash hammering, potentiometer wear)."""
    return w.reversals * s.reversals


def stand_pose(env, s, w):
    """Commanded to stand still: stand at home (feet flat, torso upright), not in a pose of its own.
    Microduck's pose reward does the same, tight at zero command."""
    if not env.command.standing:
        return 0.0
    return w.stand_pose * float(np.mean((s.q - env.robot.home_joint) ** 2))


def stand_feet(env, s, w):
    """Commanded to stand: one foot ahead of the other (stopped mid-stride and stayed there), per 5 cm.
    stand_pose alone let the policy keep the split stance rather than take the steps that square it."""
    if w.stand_feet == 0 or not env.command.standing:
        return 0.0
    return w.stand_feet * min(abs(s.feet_x), 0.1) / 0.05


def stand_still(env, s, w):
    """Not moving while commanded to walk, forward or backward: 0 at >= half the commanded speed, 1 when
    stopped. Slow commands count too: from 0.05 m/s (above 0.1 only, the policy learned to stand still
    at 0.1 m/s and when told to back up)."""
    forward = env.command.forward
    if abs(forward) > 0.05:
        return w.stand_still * float(np.clip(1.0 - s.vx / (0.5 * forward), 0.0, 1.0))
    return 0.0


def stand_still_moves(env, s, w):
    """stand_still for the other moves: not side-stepping on a sideways command (from 0.05 m/s), not
    turning on a turn-in-place command (from 0.2 rad/s). Without it standing still there cost only the
    small tracking_lat_yaw term, and no policy side-stepped."""
    if w.stand_still_moves == 0 or abs(s.cmd[0]) > 0.05:
        return 0.0
    if abs(s.cmd[1]) > 0.05:
        return w.stand_still_moves * float(np.clip(1.0 - s.vy / (0.5 * s.cmd[1]), 0.0, 1.0))
    if abs(s.cmd[2]) > 0.2:
        return w.stand_still_moves * float(np.clip(1.0 - s.ang_world[2] / (0.5 * s.cmd[2]), 0.0, 1.0))
    return 0.0


PENALTY_TERMS = (path_offset, orientation, ang_vel_xy, lin_vel_z, base_height, knee_hyperextension,
                 hip_roll, hip_roll_inward, action_rate, action_acc, joint_acc, servo_load,
                 servo_saturation, servo_overload, backdrive, impact, foot_slip, joint_limits,
                 feet_distance, energy, symmetry, gait_mismatch, footstep, reversals, stand_still, stand_still_moves,
                 stand_pose,
                 stand_feet, double_support)

# Free while recovering (1 s after a shove, the torso tilted beyond recover_tilt_deg, or stand_settle_s after
# a stop): otherwise they punish the quick extra step that catches a fall or squares the feet. A threshold the
# robot can lean past all the time is a loophole: juan_v7_15c leaned 9.4 deg (66% of steps past 8) to switch
# them off.
PAUSED_WHILE_RECOVERING = ("symmetry", "gait_mismatch", "footstep", "reversals", "stand_pose", "stand_feet",
                           "double_support")


def compute(env, s):
    """All terms for this step. Sets s.tracking, s.speed_error and s.recovering; returns
    (reward without the termination penalty, task terms, penalties, penalty sum)."""
    w = env.cfg.rewards
    # How well the speed command is met, in [0, 1]: a narrow kernel for precision plus a broad one
    # so that creeping forward already beats standing still. Sideways speed counts too.
    # (speed per step, or averaged over tracking_window_s: env._measure)
    err = s.trk_vx - s.cmd[0]
    err2 = err ** 2 + (s.trk_vy - s.cmd[1]) ** 2
    share = w.tracking_broad_share
    s.tracking = ((1 - share) * np.exp(-err2 / w.tracking_sigma2)
                  + share * np.exp(-err2 / w.tracking_broad_sigma2))
    s.speed_error = abs(err)
    env.episode.speed_err_sum += np.sqrt(err2)

    if w.reward_mode in ("sum", "stepping"):
        moving = not env.command.standing and (np.hypot(*s.cmd[:2]) >= 0.05 or abs(s.cmd[2]) >= 0.1)
        task = {f.__name__: f(env, s, w) for f in TASK_TERMS}
        gated = ("tracking_vel",) if w.reward_mode == "sum" else tuple(k for k in task if k not in STEPPING_TERMS)
        for k in gated:
            task[k] *= s.tracking
        if not moving:
            for k in STEPPING_TERMS:
                task[k] = 0.0
    elif w.reward_mode == "product":
        task = {f.__name__: s.tracking * f(env, s, w) for f in TASK_TERMS}
    else:
        raise ValueError(f"reward_mode must be 'product', 'sum' or 'stepping', not {w.reward_mode!r}")
    task.update({f.__name__: f(env, s, w) for f in FREE_RUN_TERMS})
    pen = {f.__name__: f(env, s, w) for f in PENALTY_TERMS}
    s.recovering = (env.episode.t - env.episode.last_push < 1.0
                    or np.linalg.norm(s.grav[:2]) > np.sin(np.radians(w.recover_tilt_deg)))
    s.recovering |= env.command.standing and env.episode.t - env.command.stand_since < w.stand_settle_s
    if s.recovering:
        for k in PAUSED_WHILE_RECOVERING:
            pen[k] = 0.0
    penalty = sum(pen.values())
    if w.penalty_curriculum:
        env.curriculum.penalty_steps += 1
        penalty *= curriculums.penalty_factor(env)
    reward = (w.alive + sum(task.values())) * float(np.exp(-penalty))
    if w.clip_negative:
        reward = max(reward, 0.0)
    return reward, task, pen, penalty
