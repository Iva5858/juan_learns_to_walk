"""Configuration of the locomotion task: the robot, commands, rewards and randomization.

Every tunable number lives here. A run saves its EnvConfig as runs/<name>/config.json, and
EnvConfig.load reads it back.
"""
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from biped_rl.robots import juan

__all__ = ["RobotConfig", "CommandConfig", "RewardWeights", "RandomizationConfig", "EnvConfig"]


@dataclass
class RobotConfig:
    """Which robot, and its servos. Defaults: Juan (biped_rl/robots/juan.py)."""
    model_path: str = juan.MODEL_PATH       # relative to the project
    foot_bodies: tuple = juan.FOOT_BODIES   # (left, right) body names in the MJCF
    # The servo model (PD control + torque-speed curve) runs in the environment, so the MJCF's
    # actuator type does not matter.
    stall_torque: float = juan.STALL_TORQUE
    no_load_speed: float = juan.NO_LOAD_SPEED
    # Past no-load speed the motor's back-voltage exceeds the battery's and it brakes (the torque-speed line
    # continues below 0). Off, a joint carried by momentum spins free: getup_36 swung knees at 11 rad/s in sim,
    # the real servos never passed 5.1 (robot logs 2026-11-08). On with use_measured_servos() and for getup.
    overspeed_brake: bool = False
    kp: float = juan.KP
    kd: float = juan.KD
    # Joints used by posture terms and the mirror map (names in the MJCF; missing names are skipped).
    knee_joints: tuple = juan.KNEE_JOINTS
    hip_roll_joints: tuple = juan.HIP_ROLL_JOINTS
    mirror_pairs: tuple = juan.MIRROR_PAIRS


@dataclass
class CommandConfig:
    """Forward, sideways and turn-rate commands plus "stand", re-drawn every few seconds. Walking many
    ways is what lets a policy step out of trouble, and it is what joystick steering needs."""
    lateral_range: tuple = (-0.15, 0.15)    # sideways speed [m/s], + = left
    yaw_rate_range: tuple = (-0.6, 0.6)     # turn rate [rad/s], + = left (~35 deg/s)
    backward_speed: float = 0.15            # forward speeds are drawn from [-backward_speed, top]
    stand_prob: float = 0.1                 # share of commands that are "stand still, feet down"
    # Shares of the walking commands that do one thing only, so each is practised on its own (mixed
    # in with the rest, turning in place and walking backward are rare and come out weak):
    turn_in_place_prob: float = 0.2         # only turn
    backward_prob: float = 0.1              # only walk backward, at [0, backward_speed]
    sideways_prob: float = 0.1              # only walk sideways, within lateral_range
    fast_prob: float = 0.0                  # only walk forward fast: the top quarter of the speed range
                                            # (otherwise fast commands are rare); 0 = off
    straight_prob: float = 0.3              # of the remaining commands: no sideways or turn part
    resample_interval: tuple = (2.0, 8.0)   # s between new commands within an episode
    min_command: float = 0.0                # m/s: a walking command slower than this (sideways and forward together)
                                            # is raised to it, same direction (ToddlerBot: 0.05); 0 = off
    # Forward speed: the top of the range grows (speed curriculum) while the robot tracks its top
    # commands through whole, safe episodes, up to speed_limit: the sim finds the real top speed.
    speed_range: tuple = (0.0, 0.4)         # starting range [m/s]
    speed_limit: float = 1.0                # curriculum ceiling [m/s]
    curriculum_step: float = 0.05           # m/s per promotion / demotion
    # Gait clock: the rhythm speeds up with the command (a fixed rhythm caps the top speed at
    # longest step / step time).
    gait_period: float = 0.8                # s per full left+right cycle, standing or slow
    gait_period_fast: float = 0.45          # s per cycle at fast_speed and above
    fast_speed: float = 0.8                 # m/s
    swing_ratio: float = 0.45               # fraction of the cycle each foot is in the air (< 0.5: double support)
    swing_height: float = 0.025             # target sole clearance during swing [m]
    # Free run (the speed stage): every command is this (forward, sideways, turn rate), never "stand", and
    # the reward is speed itself (RewardWeights.net_speed). () = off
    go_command: tuple = ()
    go_turn_range: tuple = ()               # rad/s (+ = left): with go_command, a turn rate from this range at every new
                                            # command (resample_interval), so the dashboard can steer it; () = straight
    clock: bool = True                      # the gait clock in the observation; False: always (0, 0), so no
                                            # rhythm is suggested (the free run finds its own cadence)


@dataclass
class RewardWeights:
    """reward = (alive + tracking * sum(task terms)) * exp(-sum(penalties)) [+ termination]

    * tracking = how well the speed command is met (1 = exact). Every task term is multiplied by it,
      so heading, rhythm and foot lift only pay while moving at the commanded speed: standing still
      at a 0.3 m/s command earns ~0.
    * Penalties scale the reward down instead of being subtracted: the reward is never negative
      (falling early never pays) and penalties still bite when things go badly.
    Each term is a function of the same name in mdp/rewards.py.
    """
    # --- task terms (x tracking) ---
    tracking_vel: float = 3.0               # the tracking factor itself
    # tracking = (1-share) * exp(-err^2 / sigma2) + share * exp(-err^2 / broad_sigma2), err in m/s. The
    # broad part makes creeping beat standing (needed to learn to walk at all); once it walks, a
    # forgiving kernel lets it trade speed for small penalty savings, so it is sharpened.
    tracking_sigma2: float = 0.008
    tracking_broad_sigma2: float = 0.08
    tracking_broad_share: float = 0.15
    # s: the speed that tracking compares with the command is the torso's average over this window (one stride,
    # ~gait_period) instead of each 20 ms step. A gait speeds up and slows down within every stride (+-0.15-0.25 m/s
    # on v7_49), which the narrow kernel punishes: on a 0.1 m/s command (all backward and sideways ones), walking
    # it exactly earned 0.52 and standing still 0.38, so no policy since v7_20 stepped backward or sideways.
    # Averaged over 0.8 s: 0.90 vs 0.38. 0 = off (per step, as before)
    tracking_window_s: float = 0.0
    # How the terms combine (out/reports/Biped velocity reward and run setup.md):
    #   "product": (alive + tracking x each task term) x exp(-penalties): the gait terms pay only while the speed is
    #              met, so a first clumsy step in a new direction earns nothing more than standing still
    #   "sum":     (alive + tracking_vel x tracking + the other task terms) x exp(-k_c x penalties): the gait terms
    #              pay on their own (as in legged_gym, humanoid-gym, MuJoCo Playground), except swing/lift/step
    #              terms while the command is ~zero (feet stay down when told to stand). FLAW (juan_v13_scratch, 11M
    #              steps: a statue): heading, tracking_lat_yaw and gait_contact pay a robot standing still in full
    #              (2.49/step standing vs 2.58 walking at 0.2 m/s)
    #   "stepping": as "sum", but heading, tracking_lat_yaw and gait_contact stay x tracking (as in "product"): only
    #              the stepping terms (STEPPING_TERMS) pay without the speed being met
    reward_mode: str = "product"
    # humanoid-gym's low_speed: along the commanded direction, -2 when moving the wrong way, -1 when slower than half
    # the command, +1.2 within 0.8-1.2x of it, x this weight; only for commands of at least min_command. 0 = off
    low_speed: float = 0.0
    # Each step's reward is kept at 0 or above (before the fall penalty), as legged_gym's only_positive_rewards: with
    # low_speed a statue's step can be negative, and a robot paid negative rewards learns to fall to end the episode
    clip_negative: bool = False
    # Penalty curriculum (Hwangbo et al. 2019, ANYmal): every penalty and the shoves x k_c, which starts at k0 and
    # grows as k_c <- k_c^kd; never the speed objective. (k0, control steps of ONE environment at which k_c reaches
    # 0.9: x n_envs for the whole run). Their k0 = 0.3 "to prevent the initial tendency to stand still". () = off
    penalty_curriculum: tuple = ()
    tracking_lat_yaw: float = 0.5           # sideways speed and turn rate as commanded
    heading: float = 1.0                    # facing the target heading
    gait_contact: float = 1.0               # feet on the ground when the gait clock says stance
    feet_clearance: float = 0.3             # swing sole reaches swing_height (no shuffling, no toe drag)
    # Faster, longer-striding gaits (0 = off; juan_v7_15 on). Both pay once per touchdown.
    step_length: float = 0.0                # foot lands ahead of the other one in the walking direction,
    step_length_target: float = 0.12        # ...up to this far [m] (speed = step length x cadence)
    feet_air_time: float = 0.0              # foot stays up for the swing the gait clock plans (no early taps)
    lift_height: float = 0.01               # m: a foot counts as stepping only above this (not skimming the floor)
    # Dense versions (0 = off; juan_v7_15c on): they pay for every bit of progress, so training can
    # find its way out of a shuffle (the touchdown terms above pay nothing until a full step happens).
    swing_lift: float = 0.0                 # swing foot's height, linear up to swing_height
    swing_reach: float = 0.0                # swing foot moving in the commanded direction while lifted
    # Free run (CommandConfig.go_command; 0 = off). Not x tracking: there is no speed to track.
    net_speed: float = 0.0                  # per m/s of the centre of mass's net progress along the heading over
                                            # the last net_speed_window_s (no cap; rocking and lunges net ~0)
    net_speed_window_s: float = 1.0
    net_speed_slip: float = 0.0             # x the feet's sliding speed on the floor (mean of both feet, same window)
                                            # taken off the net speed: gliding is not speed (juan_v11_speed: a third
                                            # of its 0.45 m/s); 0 = off
    free_air_time: float = 0.0              # per s each foot was really lifted (above lift_height) beyond
                                            # free_air_min at its touchdown, up to free_air_cap; x the net speed
                                            # up to free_air_speed (marching in place earns nothing). No clock:
                                            # against the high-cadence shuffle (juan_v8j), any cadence above it
    free_air_min: float = 0.1               # s
    free_air_cap: float = 0.3               # s
    free_air_speed: float = 0.1             # m/s
    swing_knee: float = 0.0                 # per foot off the floor: its knee bent (either way, bird knees too) up to
    swing_knee_deg: float = 40.0            # this far, x the net speed up to free_air_speed; 0 = off (juan_v11 walked
                                            # stiff-legged, clearing the floor by tilting its pelvis)
    fall_refund_s: float = 0.0              # s: a fall or hardware stop takes back the net_speed paid over this
                                            # long before it (a dive forward earns ~0, not +75); 0 = off
    # Reference gait (mdp/reference.py, a walk engine; BD-X / Open Duck Mini): reward for the joints being near its
    # angles, exp(-sum of squared errors / ref_joints_sigma2) [rad^2], 0..ref_joints per step; not x tracking, so
    # stepping pays before the speed is right (from scratch, standing still was the optimum: v8-v10). 0 = off
    ref_joints: float = 0.0
    ref_joints_sigma2: float = 0.25
    reference_foot_x: float = 0.0           # m: the reference's feet ahead of their home place (- = behind)
    reference_sway: float = 0.0             # m: the reference's sideways body shift over the stance foot
    # --- survival ---
    alive: float = 0.2                      # small: survival alone must not be worth standing still for
    termination: float = -10.0              # once, on a fall or a hardware limit
    # --- penalties (positive; reward *= exp(-sum)) ---
    # following the command
    path_offset: float = 2.0                # distance^2 from the commanded path [m^2] (0.02 at 10 cm)
    stand_still: float = 1.0                # moving < 50% of a walking command (0 at half speed, 1 stopped)
    stand_still_moves: float = 0.0          # the same for side-step and turn-in-place commands
    stand_pose: float = 20.0                # commanded to stand: joints away from home, mean [rad^2]
    stand_feet: float = 0.0                 # commanded to stand: one foot ahead of the other, per 5 cm
                                            # (7 deg off costs ~0.26, 2 deg of balancing ~0.02)
    # posture
    orientation: float = 2.0                # torso tilt (roll, pitch)
    ang_vel_xy: float = 0.05                # torso wobble
    lin_vel_z: float = 0.5                  # torso bouncing
    base_height: float = 50.0               # centre of mass below its home height [m^2] (no crouch-walking)
    knee_hyperextension: float = 2.0        # knee bent backwards [rad] (no bird-legged gait)
    hip_roll: float = 1.0                   # hip roll away from 0 [rad^2] (no splayed, waddling legs)
    hip_roll_free_deg: float = 0.0          # ...only beyond this far either way (the sway a gait needs is free;
                                            # juan_v11 swung each leg out to its 19 deg end stop); 0 = from 0
    hip_roll_inward: float = 5.0            # per rad of inward roll: the 5 deg inward joint limit is a margin,
                                            # not a target (5 deg inward costs ~0.44)
    # smooth motion
    action_rate: float = 0.5                # 1st difference of the actions
    action_acc: float = 0.2                 # 2nd difference of the actions (jerk)
    joint_acc: float = 1e-6                 # joint accelerations [rad/s^2]
    # servo protection
    servo_load: float = 0.5                 # (tau / stall)^2: heat and gear wear
    servo_saturation: float = 1.0           # time spent on the torque-speed limit
    servo_overload: float = 30.0            # ((|tau| - 0.8 stall) / stall)^2 per joint, above 80% of stall
    backdrive: float = 5.0                  # joint forced faster than the servo's no-load speed (landings
                                            # spinning the gearbox backwards: how hobby-servo gears break)
    joint_limits: float = 5.0               # approaching the mechanical end stops
    energy: float = 0.01                    # mechanical power [W]
    # feet
    impact: float = 3.0                     # landing force above impact_threshold
    impact_threshold: float = 1.5           # x body weight
    foot_slip: float = 2.0                  # sole sliding while on the floor
    feet_distance: float = 5.0              # feet closer than min_feet_distance (legs colliding)
    min_feet_distance: float = 0.08         # m, sideways in the torso frame (home 0.118; they touch at 0.05)
    # gait shape and wear (penalties count events: many small motions are not free)
    symmetry: float = 3.0                   # each leg now vs the other half a stride ago, mirrored [rad^2]
    gait_mismatch: float = 0.5              # share of feet on/off the ground against the gait clock
    footstep: float = 1.0                   # steps beyond the gait clock's: fewer steps, fewer impacts
    reversals: float = 0.1                  # per servo direction reversal (backlash hammering, pot wear)
    double_support: float = 0.0             # both feet loaded while the clock says one should swing (0 = off)
    stand_settle_s: float = 0.0             # s after a stand command when the gait penalties stay paused, so
                                            # it can step its feet square after stopping a walk; 0 = off
    recover_tilt_deg: float = 8.0           # torso tilt counted as recovering (gait penalties paused); juan_v7_15d: 20
    # --- hardware limits: crossing one ends the episode like a fall (the robot "broke") ---
    break_impact: float = 3.0               # landing above this x body weight
    break_impact_after_s: float = 0.0       # the landing check starts this long into an episode: a start with one
                                            # foot a few mm up lands it hard on the stiff-contact model (v7: 73 of 200
                                            # starts ended in 0.1 s); 0 = from the start
    break_joint_speed: float = 1.3          # joint forced above this x no-load speed...
    break_requires_load: float = 0.5        # ...while the servo pushes back with more than this x stall
                                            # torque (a limb coasting with the servo barely engaged does
                                            # not strip gears)
    # The speed curriculum only promotes after an episode that stayed under all of these:
    safe_torque: float = 0.8                # x stall torque
    safe_joint_speed: float = 1.0           # x no-load speed
    safe_impact: float = 2.0                # x body weight


@dataclass
class RandomizationConfig:
    """What differs from episode to episode (enabled=False: the nominal robot, no noise, no pushes)."""
    enabled: bool = True
    # --- world ---
    friction: tuple = (0.35, 0.8)           # TPU 95A soles on ceramic tile (estimate, nominal 0.55 in
                                            # scripts/model/postprocess_onshape.py): dusty to clean and matte
    floor_tilt_deg: float = 3.0             # slope, as tilted gravity
    # --- body. Each part x mass_scale, then the whole robot x total_mass_scale, then the torso (battery,
    # Pi, wiring: a heavy, high torso is the hard case) x torso_mass_scale. The current model is 1694 g
    # (biped_v7_mujoco, weighed Nov 17; juan/ is 1627 g, Nov 7); the scales apply to the model's own mass.
    mass_scale: tuple = (0.9, 1.1)          # per part (and its inertia)
    total_mass_scale: tuple = (1.0, 1.15)   # whole robot
    torso_mass_scale: tuple = (1.0, 1.25)   # torso only
    com_offset: float = 0.015               # torso centre-of-mass shift [m]
    com_bias: tuple = ()                    # fixed torso centre-of-mass shift [m] (x, y, z) in every episode, on top of
                                            # com_offset and at any difficulty: one robot's own off-centre weight (Juan,
                                            # Dec 3 2026: stands ~3 deg right, matched by y = -0.02 in sim). () = off
    # --- servos. Torque and speed scale with battery voltage (rated at 11.1 V; a 3S pack goes from
    # 12.6 V full, x1.13, to ~10.5 V near empty, x0.95, and the lower bound leaves room for servo
    # variance and heat): one draw scales both, +-5% per servo on top.
    servo_strength: tuple = (0.85, 1.13)
    kp_scale: tuple = (0.7, 1.3)
    kd_scale: tuple = (0.7, 1.3)
    armature_scale: tuple = (0.5, 1.5)
    frictionloss_scale: tuple = (0.5, 2.0)
    backlash: tuple = (0.0, 0.017)          # rad (0-1 deg) of gear slack per joint: no restoring torque inside it
    # With a joint-play model (scripts/model/add_joint_play.py: a passive hinge with the measured free gap after each
    # servo), each gap x a draw from this range per episode; () = the model's own gaps. Set backlash to (0, 0) then:
    # the play joints replace it.
    joint_play_scale: tuple = ()
    # Draw a randomized robot up to this many times until it holds the home pose with the servos locked, within 15 deg
    # of upright after 1.5 s
    # (BipedEnv.can_stand); 0 = off. With joint play, ~30% of full-strength draws cannot stand at all: training on them
    # teaches nothing and holds the physics curriculum back.
    reject_unstandable: int = 0
    stand_check_s: float = 1.5              # s the standing check holds home (1.5: some robots that pass it fall within 15 s,
                                            # the same for every policy, Dec 3 tests); 5 for new runs
    stand_check_from: float = 0.0           # physics difficulty from which reject_unstandable checks (below it
                                            # every robot stands: 0/60 at 0, 8/60 at 0.2); the check is a 46 ms
                                            # reset (51 steps) that stalls all workers in lockstep. 0 = always
    joint_resolution: float = 0.0042        # rad: the HTD-35H reports 0-1000 counts over 240 deg
    joint_offset: float = 0.03              # rad: per-servo zero calibration error (+-1.7 deg)
    # --- delays. A new target applies `latency` into a control step, then `action_delay_steps` whole
    # 20 ms steps later: 25-59 ms in all (the servo starts moving 24-28 ms after a command, and reading
    # 4 servos takes ~15 ms, all 8 on the one bus about twice that). The real robot measures 70-90 ms
    # (EnvConfig.use_measured_servos).
    latency: tuple = (0.005, 0.019)         # s
    action_delay_steps: tuple = (1, 2)
    # The delay of the nominal robot (randomization off: the perfect-physics stages). 0 lets a policy use servos
    # that react instantly: juan_v8's free run found a 9.5 steps/s shuffle the real servos (3-4 steps late)
    # could never drive.
    nominal_delay_steps: int = 0
    nominal_delay_range: tuple = ()         # (lo, hi): instead, a delay drawn per episode from lo..hi steps on the
                                            # nominal robot (a policy that only knew 1 step fell at 0 and at 2:
                                            # juan_v11e; the robot measured 3-4); () = off
    obs_delay_steps: tuple = (0, 1)         # IMU and joint readings are this many steps old
    # --- IMU. Errors that stay the same through an episode (accelerometer offset and mounting, gyro
    # zero-rate offset) matter more than its white noise.
    imu_tilt_bias_deg: float = 2.5          # +- per axis (roll, pitch) of the gravity reading
    gyro_bias: float = 0.02                 # rad/s, +- per axis
    # Servo buzz shaking the torso (on the robot: 0.5-2.7 rad/s rms on the gyro while standing, 15-20 Hz,
    # mostly pitch): rms on pitch (roll and yaw 0.4x) and frequency drawn per episode.
    gyro_vibration: tuple = (0.0, 1.2)      # rad/s rms
    gyro_vibration_hz: tuple = (14.0, 20.0)
    # The robot low-passes the gyro the policy sees (robot/imu.py, GYRO_LOWPASS_HZ), and so does the
    # simulator, also on the nominal robot. 0 = off.
    gyro_lowpass_hz: float = 4.0
    # --- sensor noise, every step ---
    noise_gravity: float = 0.03
    noise_gyro: float = 0.1                 # rad/s
    noise_yaw: float = 0.03                 # rad, IMU heading
    noise_joint_pos: float = 0.01           # rad
    noise_joint_vel: float = 0.5            # rad/s
    # --- starting state (as in Berkeley Humanoid Lite): a perturbed crouch, already moving, so
    # recovering from odd states is practised from the first step. Joint angles = home x a per-joint
    # scale (hip roll's home is 0: it keeps the small additive noise only).
    reset_joint_scale: tuple = (0.7, 1.3)
    # Starting some episodes where the getup policy hands over (scripts/getup_pool.py: the robot's exact state,
    # often a 20+ cm lunge), commanded to stand for START_POOL_STAND_S, then commands as usual: the walker
    # learns to step out of it into its stance. None / 0 = off.
    start_pool: str = None
    start_pool_prob: float = 0.0
    reset_lin_vel: float = 0.2              # m/s, +- per horizontal axis
    reset_ang_vel: float = 0.5              # rad/s, +- per axis
    # --- shoves: a velocity kick to the torso every push_interval ---
    push_interval: tuple = (2.0, 4.0)       # s
    push_velocity: float = 0.4              # m/s: the cap with the push curriculum; without it, the range
                                            # per axis (the evaluation's standard test: 0.3)
    # Push curriculum (Kumar's "region of attraction"): 8 directions relative to the robot, each with its
    # own strength. A direction gets push_step stronger once the robot stays up (no fall within 2 s)
    # through push_success of push_window shoves from it, weaker otherwise; each shove is 0.75-1.1x its
    # direction's strength. The policy trains at the edge of what it can take from each side.
    push_curriculum: bool = True
    push_start: float = 0.05                # m/s, every direction's first strength
    push_step: float = 0.02                 # m/s
    push_window: int = 10
    push_success: float = 0.9
    # Physics curriculum: the hardest realism (extra delay steps, extra mass, gear slack, servo zero error,
    # IMU tilt and gyro bias, gyro buzz) is scaled by a difficulty level from 0 (none of it) to 1 (the
    # full ranges above). Each training env raises it by difficulty_step after difficulty_success of its
    # last difficulty_window episodes stayed up, and lowers it otherwise. Switching all of it on at once
    # made the policy fall in 60-95% of episodes and unlearn the walk it had.
    physics_curriculum: bool = True
    difficulty_start: float = 0.0
    difficulty_step: float = 0.05
    difficulty_window: int = 20
    difficulty_success: float = 0.8
    difficulty_ignores_breaks: bool = False # hardware-limit stops don't count as failures for the physics curriculum
                                            # (they are still punished and end the episode): in juan_v7_48 they were half
                                            # the failures and held the strength at 0.55-0.63; False = they count


# Settings that saved run configs may still carry, dropped when loading: at the value given (the one today's
# code behaves as), or at any value (None) for the older ones. A run that used a removed feature at another value
# (the v8 free run and the v9 reference gait, removed in November 2026) is refused rather than run differently.
REMOVED = {
    "rewards.gate_gait": None, "mirror_symmetry": None, "robot.joint_feedback": None, "command.mode": None,
    "rewards.flight": None, "rewards.step_timing": None, "rewards.posture_symmetry": None,
    "randomization.voltage_coupled": None, "randomization.servo_speed": None,
    "command.fixed_forward": 0.0, "command.min_speed": 0.0, "command.reference_gait": False,
    "rewards.lift_partial": False, "rewards.gait_floor": 0.0, "rewards.penalty_scale": 1.0,
    "rewards.forward_speed": 0.0, "rewards.forward_speed_cap": None, "rewards.knee_bend": 0.0,
    "rewards.knee_bend_dir": None, "rewards.imitation": 0.0, "rewards.imitation_sigma_deg": None,
    "rewards.imitation_terminate_deg": 0.0, "rewards.short_step": 0.0, "start_poses": ("home",),
}


@dataclass
class EnvConfig:
    robot: RobotConfig = field(default_factory=RobotConfig)
    command: CommandConfig = field(default_factory=CommandConfig)
    rewards: RewardWeights = field(default_factory=RewardWeights)
    randomization: RandomizationConfig = field(default_factory=RandomizationConfig)
    control_hz: float = 50.0     # policy rate
    action_scale: float = 0.5    # rad of servo target offset from the home pose per unit action; or one
                                 # per joint (robot/joints.py order): scripts/rescale_actions.py
    smoothness_scale: float = None  # rad per unit action that action_rate and action_acc count in
                                    # (None = action_scale): a rescaled policy keeps its smoothness costs
    action_filter: float = 0.5   # EMA on the actions (1 = off); the robot uses the same filter
    history: int = 3             # past sensor frames stacked into the observation
    # The pose actions, observations and the start are measured from ("home" everywhere in the code):
    # "home" = the crouch keyframe; "straight" = every joint 0, legs straight (the speed stage: no pose bias).
    neutral_pose: str = "home"
    episode_seconds: float = 20.0

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        nested = {"robot": RobotConfig, "command": CommandConfig,
                  "rewards": RewardWeights, "randomization": RandomizationConfig}

        def tup(v):  # JSON turns tuples into lists
            return tuple(map(tup, v)) if isinstance(v, list) else v

        def keep(name, value):
            if name not in REMOVED:
                return True
            if REMOVED[name] is not None and tup(value) != REMOVED[name]:
                raise ValueError(f"{name} = {value}: a removed feature (see env_cfg.REMOVED); this run needs older code")
            return False

        d = {k: v for k, v in d.items() if keep(k, v)}
        for k in nested:
            d[k] = {kk: v for kk, v in d.get(k, {}).items() if keep(f"{k}.{kk}", v)}
        return cls(**{k: nested[k](**{kk: tup(v) for kk, v in d[k].items()}) if k in nested else tup(v)
                      for k, v in d.items()})

    @classmethod
    def load(cls, run):
        """A run's saved configuration (<run>/config.json)."""
        return cls.from_dict(json.loads((Path(run) / "config.json").read_text()))

    def use_measured_servos(self):
        """The servo model fitted from the real robot (biped_rl/robots/juan.py), to test how a policy
        will do on it."""
        self.robot.kp = juan.MEASURED_KP
        self.robot.no_load_speed = juan.MEASURED_NO_LOAD_SPEED
        self.robot.stall_torque = juan.MEASURED_STALL_TORQUE
        self.robot.overspeed_brake = True
        self.randomization.action_delay_steps = juan.MEASURED_DELAY_STEPS
        return self
