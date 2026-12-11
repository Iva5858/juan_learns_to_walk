"""Training callbacks: the TensorBoard dashboard, walking clips, saving the best model's
normalization statistics."""
from pathlib import Path

import imageio
import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import Video

from biped_rl.tasks.locomotion import BipedEnv, EnvConfig


class TrainingDashboard(BaseCallback):
    """TensorBoard charts, grouped and ordered (TensorBoard sorts groups by name):

    1_overview    is it learning: falls, hardware-limit stops, episode length, speed error, top speed
    2_commands    does it do what it's told: error per command axis, heading, path drift
    3_hardware    is it gentle on the servos: torque, joint speed, landing impact, saturation
    4_gait        what the walk looks like: double support, flight, action change, body height
    5_rewards     task terms with a non-zero weight, and the share of reward kept after penalties
    6_penalties   penalties summed into a few groups (log_details=True: also every single term)
    """

    PENALTY_GROUPS = {
        "path": ("path_offset", "stand_still", "stand_still_moves"),
        "posture": ("orientation", "ang_vel_xy", "lin_vel_z", "base_height", "knee_hyperextension",
                    "hip_roll", "hip_roll_inward", "stand_pose"),
        "smoothness": ("action_rate", "action_acc", "joint_acc", "reversals"),
        "servo_protection": ("servo_load", "servo_saturation", "servo_overload", "backdrive", "energy",
                             "joint_limits"),
        "feet_and_impacts": ("impact", "foot_slip", "feet_distance", "footstep"),
        "gait_shape": ("symmetry", "gait_mismatch", "double_support"),
    }

    SAMPLE_EVERY = 4

    def __init__(self, cfg, log_details=False):
        super().__init__()
        self.dt = 1.0 / cfg.control_hz
        self.weights = cfg.rewards
        self.log_details = log_details
        self.group_of = {term: g for g, terms in self.PENALTY_GROUPS.items() for term in terms}

    def _on_rollout_start(self):
        self._sums, self._count, self._ends = {}, 0, {"fell": 0, "broke": 0, "survived": 0}
        self._ep_seconds = []
        self._backward = np.zeros(2)  # speed reached, speed commanded, over backward commands

    def _add(self, key, value):
        self._sums[key] = self._sums.get(key, 0.0) + float(value)

    def _on_step(self):
        # Statistics from every SAMPLE_EVERY-th step (episode ends from every step): the per-robot Python
        # bookkeeping was 16% of the training time; a quarter of the steps gives the same averages.
        sample = self.n_calls % self.SAMPLE_EVERY == 0
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if sample:
                self._count += 1
                self._add("2_commands/forward_error_mps", info["speed_error"])
                self._add("2_commands/sideways_error_mps", abs(info["lateral_velocity"] - info["command_lateral"]))
                self._add("2_commands/turn_rate_error_radps", abs(info["yaw_rate"] - info["command_yaw_rate"]))
                self._add("2_commands/heading_error_deg", info["heading_error_deg"])
                self._add("2_commands/path_drift_cm", 100 * info["lateral_offset"])
                if info["command"] < -0.03:
                    self._backward += (info["forward_velocity"], info["command"])
                self._add("1_overview/speed_error_mps", info["speed_error"])
                self._add("1_overview/net_speed_mps", info["net_speed"])
                self._add("1_overview/feet_sliding_mps", info["slip_speed"])
                self._add("1_overview/top_speed_command_mps", info["speed_max"])
                self._add("1_overview/push_strength_mps_avg_direction", info["push_level_mean"])
                self._add("1_overview/push_strength_mps_weakest_direction", info["push_level_min"])
                self._add("1_overview/physics_difficulty", info["physics_difficulty"])
                self._add("1_overview/penalty_factor", info.get("penalty_factor", 1.0))
                self._add("3_hardware/peak_torque_x_stall", info["peak_torque_stall"])
                self._add("3_hardware/peak_joint_speed_x_servo_max", info["max_joint_speed_ratio"])
                self._add("3_hardware/landing_force_x_body_weight", info["peak_force_bw"])
                self._add("3_hardware/servo_saturation_pct", 100 * info["saturation"])
                self._add("4_gait/double_support_pct", 100 * info["double_support"])
                self._add("4_gait/flight_pct", 100 * info["flight"])
                self._add("4_gait/action_change", info["action_delta"])
                self._add("4_gait/body_height_m", info["base_height"])
                self._add("5_rewards/kept_after_penalties", info["penalty_scale"])
                for k, v in info.items():
                    if k.startswith("rew/") and getattr(self.weights, k[4:], 1.0) != 0:
                        self._add(f"5_rewards/{k[4:]}", v)
                    elif k.startswith("pen/"):
                        self._add(f"6_penalties/{self.group_of.get(k[4:], 'other')}", v)
                        if self.log_details:
                            self._add(f"7_penalty_details/{k[4:]}", v)
            if done:  # VecEnv: info of the final step; truncated = ran out of time = survived
                end = ("survived" if info.get("TimeLimit.truncated") else
                       "broke" if info.get("broke", 0) > 0.5 else "fell")
                self._ends[end] += 1
                if "episode" in info:  # added by the Monitor wrapper
                    self._ep_seconds.append(info["episode"]["l"] * self.dt)
        return True

    def _on_rollout_end(self):
        for k, v in self._sums.items():
            self.logger.record(k, v / max(self._count, 1))
        episodes = sum(self._ends.values())
        if episodes:
            self.logger.record("1_overview/falls_pct_of_episodes", 100 * self._ends["fell"] / episodes)
            self.logger.record("1_overview/hardware_limit_stops_pct_of_episodes", 100 * self._ends["broke"] / episodes)
        if self._ep_seconds:
            self.logger.record("1_overview/episode_seconds", float(np.mean(self._ep_seconds)))
        if self._backward[1] < 0:  # 0 = stands still when told to back up, 100 = full speed
            self.logger.record("2_commands/backward_speed_pct_of_command", 100 * self._backward[0] / self._backward[1])


def end_of_clip(frames, fps):
    """Hold the last frame 0.5 s, then fade to black: when a player loops the clip, the jump
    back to the start position is clearly a cut, not the robot moving."""
    last = frames[-1].astype(np.float32)
    fade = [(last * (1 - i / 10)).astype(np.uint8) for i in range(1, 11)]
    return frames + [frames[-1]] * (fps // 2) + fade


def clip_commands(cfg, speed_max):
    """What to film: one clip per kind of command the run trains on, at the speed it trains at now.
    [(label, (forward, sideways, turn rate))]: "fwd" at the speed curriculum's top if forward commands are in
    the mix, "back" at the top backward speed, "side" at the top sideways speed, "turn" at the top turn rate in
    place; only the kinds with a share in the mix."""
    c = cfg.command
    exclusive = c.turn_in_place_prob + c.backward_prob + c.sideways_prob + c.fast_prob
    mixed = exclusive < 1.0  # the rest of the commands: forward speeds from [-backward_speed, top]
    clips = []
    if speed_max > 0 and (mixed or c.fast_prob > 0):
        clips.append(("fwd", (float(speed_max), 0.0, 0.0)))
    if c.backward_speed > 0 and (c.backward_prob > 0 or mixed):
        clips.append(("back", (-float(c.backward_speed), 0.0, 0.0)))
    if c.sideways_prob > 0:
        clips.append(("side", (0.0, float(max(c.lateral_range)), 0.0)))
    if c.turn_in_place_prob > 0:
        clips.append(("turn", (0.0, 0.0, float(max(c.yaw_rate_range)))))
    return clips


# A session driven like the dashboard: (time s, forward speed m/s the driver asks for), reached at SESSION_RAMP (the
# arrow keys step 0.05 m/s; the page eases speed down). Starting, speeding up and stopping are where the real robot
# falls, so every clip has them. None = end.
SESSION_SCRIPT = ((0.0, 0.0), (2.0, 0.3), (6.0, 0.6), (10.0, 0.0), (12.5, 0.3), (15.5, 0.0), (17.5, None))
SESSION_RAMP = 0.5          # m/s per s
# The robots a session is filmed on, side by side, easiest first: (label, seed, randomization strength, shoves m/s).
# "training" = the strength and shove level the run is training at right now (its curricula), "cap" = the strongest
# shove the run trains with (push_velocity, never more: stronger shoves than training's are not a fair test), so the
# clip shows what
# the policy is being asked to handle, not only the easy cases. Each randomized panel films the first robot from its
# seed (seed, seed+100, ...) that can stand with the servos locked: some full-strength draws with joint play cannot,
# and filming those shows nothing about the policy. The first two panels are the real Juan's range.
SESSION_ROBOTS = (("nominal robot", None, 0.0, 0.0),
                  ("randomized", 1, 0.5, 0.0),
                  ("as in training", 2, "training", "training"),
                  ("hardest", 3, 1.0, "cap"))   # "cap" = the run's own shove limit (push_velocity)


def session_envs(cfg, size=(240, 320)):
    """The robots a session is filmed on (SESSION_ROBOTS): (label, seed or None, env, strength, shoves). No curricula."""
    out = []
    for label, seed, strength, shoves in SESSION_ROBOTS:
        c = EnvConfig.from_dict(cfg.to_dict())
        r = c.randomization
        shoves = r.push_velocity if shoves == "cap" else shoves
        r.physics_curriculum, r.push_curriculum = False, False
        r.enabled = r.enabled and seed is not None
        r.push_velocity = 0.0
        env = BipedEnv(c, render_mode="rgb_array", height=size[0], width=size[1])
        out.append((label, seed, env, strength, shoves))
    return out


def _caption(frame, lines, alert=None):
    """The frame with a text bar on top: lines of white text, and `alert` in red."""
    from PIL import Image, ImageDraw
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    rows = len(lines) + (alert is not None)
    draw.rectangle((0, 0, img.width, 4 + 12 * rows), fill=(0, 0, 0))
    for i, text in enumerate(lines):
        draw.text((4, 2 + 12 * i), text, fill=(255, 255, 255))
    if alert is not None:
        draw.text((4, 2 + 12 * len(lines)), alert, fill=(255, 70, 70))
    return np.asarray(img)


def film_session(act, envs, delay=None, every=4, training=(1.0, 0.3)):
    """Drive every robot in `envs` (session_envs) through SESSION_SCRIPT with policy `act(obs) -> action`, the way the
    robot is driven: settled at home, the policy takes over standing, then the dashboard's commands. Returns (frames
    side by side, one per `every` control steps; per robot (label, ended at s or None, metres forward, "FELL" or
    "HARDWARE LIMIT")). `training`: (randomization strength, shove m/s) the run trains at now, for the panels set to
    "training"."""
    state = []
    for label, seed, env, strength, shoves in envs:
        strength = training[0] if strength == "training" else strength
        shoves = training[1] if shoves == "training" else shoves
        env.curriculum.difficulty = float(strength)
        env.cfg.randomization.push_velocity = float(shoves) if env.cfg.randomization.enabled else 0.0
        if seed is not None:   # a robot that can stand at all (BipedEnv.can_stand): the first from seed, seed+100, ...
            for tries in range(30):
                env.reset(seed=seed + 100 * tries)
                if env.can_stand(seconds=5.0):   # 1.5 s let robots through that fall within 15 s (Dec 3)
                    break
            seed += 100 * tries
        label = "nominal robot" if seed is None else \
            f"{label} #{seed}: strength {strength:.2f}" + (f", shoves {shoves:.2f}" if shoves else "")
        env.reset(seed=seed or 0)
        if seed is None and delay is not None:
            env.servo.action_delay = delay
        env.settle_at_home()
        obs = env.start_policy()
        env.set_command(0.0)
        state.append({"label": label, "env": env, "obs": obs, "fell": None, "why": "", "xy": env.data.qpos[:2].copy(),
                      "yaw": env.yaw(), "dist": 0.0, "frame": env.render()})
    dt, t, cmd, frames, k = envs[0][2].dt, 0.0, 0.0, [], 0
    script = list(SESSION_SCRIPT)
    while True:
        while len(script) > 1 and t >= script[1][0]:
            script.pop(0)
        goal = script[0][1]
        if goal is None:
            break
        cmd = goal if abs(goal - cmd) <= SESSION_RAMP * dt else cmd + np.sign(goal - cmd) * SESSION_RAMP * dt
        for s in state:
            if s["fell"] is not None:
                continue
            env = s["env"]
            env.set_command(float(cmd))
            s["obs"], _, terminated, _, info = env.step(act(s["obs"]))
            s["dist"] = env.moved_since(s["xy"], s["yaw"])[0]
            if terminated:   # a fall, or a hardware limit (landing too hard, joint forced too fast): the episode ends
                s["fell"], s["why"] = t + dt, "HARDWARE LIMIT" if info.get("broke") else "FELL"
        if k % every == 0:
            panels = []
            for s in state:
                if s["fell"] is None or s["fell"] > t - dt:
                    s["frame"] = s["env"].render()
                alert = None if s["fell"] is None else f"{s['why']} at {s['fell']:.1f} s"
                panels.append(_caption(s["frame"], [s["label"], f"t {t:4.1f} s  command {cmd:.2f} m/s",
                                                     f"walked {s['dist']:+.2f} m"], alert))
            frames.append(np.concatenate(panels, axis=1))
        t += dt
        k += 1
    return frames, [(s["label"], s["fell"], s["dist"], s["why"]) for s in state]


class VideoRecorder(BaseCallback):
    """Every `freq` steps, film the current policy on the nominal robot (with the shortest servo delay
    it trains with: policies trained only with delay fall without any), one clip per kind of command it
    trains on (clip_commands): a free run films its one command, a forward-only stage only forward, a stage
    with backward / sideways / turn-in-place commands those too, each at the speed trained at the time.

    Clips go to <run>/videos/; with tensorboard=True (train.py --tb-video) the main one also to TensorBoard.

    mode="stand" films standing instead (STAND_SCRIPT): stopping from a walk forward and backward, and a
    shove of `shove` m/s from behind, in front and the side while standing; the file name says whether it
    stayed up and how far one foot ended ahead of the other.

    mode="session" films what to expect on the robot (film_session): driven like the dashboard (stand, start,
    speed up, stop, start again), side by side on the nominal robot, a randomized one at half strength, one at the
    strength and shoves the run trains at right now, and one at full strength with 0.3 m/s shoves; captioned with
    the command, the distance and any fall. The file name counts the endings and marks each panel (o up, x ended).
    """
    # (seconds, event): ("walk", forward m/s) / ("stop",) / ("shove", direction deg, robot frame: 0 = pushed
    # forward, 180 = backward, 90 = to its left) / ("end",)
    STAND_SCRIPT = ((0.0, ("walk", 0.2)), (1.5, ("stop",)), (3.0, ("shove", 180)), (5.0, ("shove", 0)),
                    (6.5, ("walk", -0.15)), (8.0, ("stop",)), (9.5, ("shove", 180)), (11.5, ("shove", 90)),
                    (13.5, ("end",)))

    def __init__(self, cfg, video_dir, freq, seconds=8.0, size=(240, 320), mode="walk", shove=0.4, tensorboard=False):
        super().__init__()
        self.mode, self.shove, self.tensorboard = mode, shove, tensorboard
        cfg = EnvConfig.from_dict(cfg.to_dict())
        self.session = session_envs(cfg, size) if mode == "session" else None
        # the shortest delay it trains with: the nominal robot's in perfect-physics stages
        rc = cfg.randomization
        # (a delay range on the nominal robot: its longest, the closest to the robot's; free-run policies trained on
        # 1-3 steps fell at once at 0, which the clips used to film)
        self.delay = int(rc.action_delay_steps[0] if rc.enabled else
                         rc.nominal_delay_range[1] if rc.nominal_delay_range else rc.nominal_delay_steps)
        cfg.randomization.enabled = False
        self.env = BipedEnv(cfg, render_mode="rgb_array", height=size[0], width=size[1])
        self.video_dir, self.freq, self.steps = Path(video_dir), freq, int(seconds / self.env.dt)
        self._last = 0

    def _clip(self, command):
        """Film one clip at a fixed command (forward, sideways, turn rate). Returns (frames, metres moved
        forward, metres moved left, degrees turned, seconds), in the start heading's frame."""
        norm = self.model.get_vec_normalize_env()
        obs, _ = self.env.reset(seed=0, options={"command": tuple(command)})
        self.env.servo.action_delay = self.delay
        xy0, yaw0 = self.env.data.qpos[:2].copy(), self.env.yaw()  # nominal physics: start heading = +x
        frames = [self.env.render()]
        for i in range(self.steps):
            action, _ = self.model.predict(norm.normalize_obs(obs), deterministic=True)
            obs, _, terminated, truncated, _ = self.env.step(action)
            if i % 2:  # 25 fps: drawing Juan's CAD meshes takes ~40 ms a frame on the CPU
                frames.append(self.env.render())
            if terminated or truncated:
                break
        dx, dy = self.env.data.qpos[:2] - xy0
        turned = np.degrees(np.unwrap([yaw0, self.env.yaw()])[1] - yaw0)
        return frames, float(dx), float(dy), float(turned), (i + 1) * self.env.dt

    def _stand_clip(self):
        """Film STAND_SCRIPT. Returns (frames, seconds until it fell or None, one foot ahead of the other at
        the end [m])."""
        env, norm = self.env, self.model.get_vec_normalize_env()
        script = list(self.STAND_SCRIPT)
        obs, _ = env.reset(seed=0, options={"command": (script.pop(0)[1][1], 0.0, 0.0)})
        env.servo.action_delay = self.delay
        frames, fell, i = [env.render()], None, 0
        while script:
            if env.episode.t >= script[0][0]:
                event = script.pop(0)[1]
                if event[0] == "end":
                    break
                if event[0] == "walk":
                    env.set_command(event[1])
                elif event[0] == "stop":
                    env.set_command(0.0)
                else:
                    angle = env.yaw() + np.radians(event[1])
                    env.episode.last_push_vec = self.shove * np.array([np.cos(angle), np.sin(angle)])
                    env.data.qvel[0:2] += env.episode.last_push_vec
                    env.episode.last_push = env.episode.t
            action, _ = self.model.predict(norm.normalize_obs(obs), deterministic=True)
            obs, _, terminated, truncated, _ = env.step(action)
            i += 1
            if i % 2:
                frames.append(env.render())
            if terminated:
                fell = env.episode.t
                break
            if truncated:
                break
        feet, yaw = env.data.xpos[env.robot.foot_bodies], env.yaw()
        ahead = np.cos(yaw) * (feet[0, 0] - feet[1, 0]) + np.sin(yaw) * (feet[0, 1] - feet[1, 1])
        return frames, fell, abs(float(ahead))

    def _on_step(self):
        if self.num_timesteps - self._last < self.freq:
            return True
        self._last = self.num_timesteps
        fps = round(1 / self.env.dt) // 2
        self.video_dir.mkdir(parents=True, exist_ok=True)
        if self.mode == "session":
            norm = self.model.get_vec_normalize_env()
            act = lambda o: self.model.predict(norm.normalize_obs(o), deterministic=True)[0]
            states = self.training_env.env_method("curriculum_state")
            rc = self.model.get_env().get_attr("cfg")[0].randomization
            strength = float(np.mean([st["difficulty"] for st in states])) if rc.physics_curriculum else 1.0
            shoves = min(float(np.mean([np.mean(st["push_level"]) for st in states])), rc.push_velocity) \
                if rc.push_curriculum else rc.push_velocity
            frames, results = film_session(act, self.session, delay=self.delay, training=(strength, shoves))
            fps = round(1 / self.env.dt) // 4
            frames = end_of_clip(frames, fps)
            falls = sum(fell is not None for _, fell, _, _ in results)
            self.logger.record("video/session_falls", falls)
            self.logger.record("video/session_nominal_m", results[0][2])
            ended = "".join("x" if r[1] is not None else "o" for r in results)   # per panel, easiest first: o up, x ended
            name = (f"step_{self.num_timesteps // 1000:06d}k_session_fell{falls}of{len(results)}_{ended}"
                    f"_nominal{results[0][2]:+.2f}m.mp4")
            imageio.mimsave(self.video_dir / name, frames, fps=fps)
            imageio.mimsave(self.video_dir / "latest.mp4", frames, fps=fps)
            return True
        if self.mode == "stand":
            frames, fell, stagger = self._stand_clip()
            frames = end_of_clip(frames, fps)
            outcome = f"fell{fell:.1f}s" if fell is not None else f"stood_stagger{100 * stagger:.0f}cm"
            self.logger.record("video/stand_fell", float(fell is not None))
            self.logger.record("video/stand_stagger_cm", 100 * stagger)
            imageio.mimsave(self.video_dir / f"step_{self.num_timesteps // 1000:06d}k_stand_shove{self.shove:.2f}_{outcome}.mp4",
                            frames, fps=fps)
            video = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).unsqueeze(0)
            if self.tensorboard:
                self.logger.record("video/stand", Video(video, fps=fps), exclude=("stdout", "log", "json", "csv"))
            imageio.mimsave(self.video_dir / "latest.mp4", frames, fps=fps)
            return True
        speed = max(st["speed_max"] for st in self.training_env.env_method("curriculum_state"))
        for k, (label, command) in enumerate(clip_commands(self.env.cfg, speed)):
            frames, dx, dy, turned, seconds = self._clip(command)
            frames = end_of_clip(frames, fps)
            if label == "side":
                value, result = command[1], f"moved{dy:+.2f}m_left"
            elif label == "turn":
                value, result = command[2], f"turned{turned:+.0f}deg"
            else:
                value, result = command[0], f"walked{dx:+.2f}m"
            self.logger.record(f"video/{label}_forward_m", dx)
            self.logger.record(f"video/{label}_left_m", dy)
            self.logger.record(f"video/{label}_turned_deg", turned)
            self.logger.record(f"video/{label}_seconds_up", seconds)
            delay = f"_delay{self.delay}" if self.env.cfg.randomization.nominal_delay_range else ""
            name = f"step_{self.num_timesteps // 1000:06d}k_{label}{abs(value):.2f}_{result}{delay}.mp4"
            imageio.mimsave(self.video_dir / name, frames, fps=fps)
            if k == 0:
                imageio.mimsave(self.video_dir / "latest.mp4", frames, fps=fps)
                if self.tensorboard:  # ~100 MB of event file per 30M-step run; the mp4s are in videos/ either way
                    video = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).unsqueeze(0)  # (1,T,C,H,W)
                    self.logger.record("video/walk", Video(video, fps=fps), exclude=("stdout", "log", "json", "csv"))
        return True


class CurriculumSnapshot(BaseCallback):
    """Cache worker curriculum state at safe points, for saving after an interrupt."""

    def __init__(self):
        super().__init__()
        self.states = None

    def _on_training_start(self):
        self.states = self.training_env.env_method("curriculum_state")

    def _on_rollout_end(self):
        self.states = self.training_env.env_method("curriculum_state")

    def _on_step(self):
        return True


class SpeedRamp(BaseCallback):
    """Raise the top forward-speed command linearly from `start` to `end` m/s over the run (in 0.05 m/s
    steps), whatever the speed curriculum would do: with SpeedProbe, shows where the robot tops out."""

    def __init__(self, start, end, total_steps):
        super().__init__()
        self.start, self.end, self.total = start, end, total_steps
        self._t0 = None

    def _on_rollout_start(self):
        if self._t0 is None:
            self._t0 = self.num_timesteps
        frac = min(1.0, (self.num_timesteps - self._t0) / max(self.total, 1))
        speed = round((self.start + frac * (self.end - self.start)) / 0.05) * 0.05
        self.training_env.env_method("set_speed_max", speed)
        self.logger.record("1_overview/speed_ramp_mps", speed)

    def _on_step(self):
        return True


class SpeedProbe(BaseCallback):
    """Every `freq` steps, the speed the current policy actually reaches at fixed forward commands, on
    randomized robots without shoves: a row in <run>/speed_probe.csv and charts in TensorBoard (speed_probe/)."""

    COMMANDS = (0.2, 0.4, 0.6, 0.8, 1.0, 1.2)

    def __init__(self, cfg, path, freq, seeds=2, seconds=10.0):
        super().__init__()
        cfg = EnvConfig.from_dict(cfg.to_dict())
        cfg.randomization.push_velocity = 0.0
        cfg.randomization.physics_curriculum = False
        self.cfg, self.path, self.freq, self.seeds, self.seconds = cfg, Path(path), freq, seeds, seconds
        self._last = None

    def _on_step(self):
        if self._last is not None and self.num_timesteps - self._last < self.freq:
            return True
        self._last = self.num_timesteps
        norm = self.model.get_vec_normalize_env()
        ceiling = max(st["speed_max"] for st in self.training_env.env_method("curriculum_state"))
        row = {"steps": self.num_timesteps, "ceiling_mps": round(ceiling, 3)}
        for cmd in self.COMMANDS:
            speeds, falls = [], 0
            for seed in range(self.seeds):
                env = BipedEnv(self.cfg.to_dict())
                obs, _ = env.reset(seed=500 + seed, options={"command": (cmd, 0.0, 0.0)})
                p0, y0 = env.data.qpos[:2].copy(), env.yaw()
                for _ in range(int(self.seconds / env.dt)):
                    action, _ = self.model.predict(norm.normalize_obs(obs), deterministic=True)
                    obs, _, terminated, _, _ = env.step(action)
                    if terminated:
                        falls += 1
                        break
                speeds.append(env.moved_since(p0, y0)[0] / env.episode.t)
            row[f"reached_at_{cmd:.1f}"] = round(float(np.mean(speeds)), 3)
            row[f"falls_at_{cmd:.1f}"] = falls
            self.logger.record(f"speed_probe/reached_mps_at_{cmd:.1f}", float(np.mean(speeds)))
        self.logger.record("speed_probe/best_reached_mps", max(row[f"reached_at_{c:.1f}"] for c in self.COMMANDS))
        new = not self.path.exists()
        with open(self.path, "a") as f:
            if new:
                f.write(",".join(row) + "\n")
            f.write(",".join(str(v) for v in row.values()) + "\n")
        return True


class SaveVecNormalize(BaseCallback):
    """Saves the normalization statistics next to best_model.zip whenever EvalCallback saves a new best."""

    def __init__(self, path):
        super().__init__()
        self.path = path

    def _on_step(self):
        self.model.get_vec_normalize_env().save(self.path)
        return True


class StallStop(BaseCallback):
    """Ends training (normally: final model saved, finetune.sh goes on to export and test) when the curricula
    stop rising: no new high of the mean physics strength plus mean top speed (curriculum_state, all training
    envs, checked every rollout) by at least `min_gain` for `patience` steps. juan_v7_48 reached its top
    strength (0.63) 26M steps in and then trained 20M more steps without a new high."""

    def __init__(self, patience, min_gain=0.01):
        super().__init__()
        self.patience, self.min_gain = patience, min_gain
        self.best, self.best_at, self.stop = None, 0, False

    def _on_rollout_end(self):
        states = self.training_env.env_method("curriculum_state")
        level = float(np.mean([st["difficulty"] for st in states]) + np.mean([st["speed_max"] for st in states]))
        if self.best is None or level >= self.best + self.min_gain:
            self.best, self.best_at = level, self.num_timesteps
        self.logger.record("1_overview/stall_steps", self.num_timesteps - self.best_at)
        if self.num_timesteps - self.best_at >= self.patience:
            print(f"StallStop: no curriculum gain of {self.min_gain} in {self.patience:,} steps "
                  f"(best {self.best:.3f} at {self.best_at:,}); stopping", flush=True)
            self.stop = True

    def _on_step(self):
        return not self.stop


class _Rate:
    """A learning-rate schedule that can be changed and still saved with the model (a lambda would drag the callback
    into the saved file)."""

    def __init__(self, value):
        self.value = float(value)

    def __call__(self, _progress):
        return self.value


class AdaptiveLR(BaseCallback):
    """rsl_rl's adaptive learning rate for SB3's PPO: after every update, the rate /1.5 when the KL between the old
    and new policy was above 2x `desired_kl`, x1.5 when below half of it, kept within [1e-5, 1e-2]. Keeps each update
    about as large as intended while the noise and rewards change (legged_gym, IsaacLab: desired_kl 0.01)."""

    def __init__(self, desired_kl=0.01, lo=1e-5, hi=1e-2):
        super().__init__()
        self.desired_kl, self.lo, self.hi = desired_kl, lo, hi
        self.lr = None

    def _on_training_start(self):
        self.rate = _Rate(self.model.lr_schedule(1.0))
        self.model.lr_schedule = self.rate
        self.lr = self.rate.value

    def _on_rollout_start(self):
        # the last update's KL is still in the logger here (SB3 dumps after collecting the next rollout)
        kl = self.model.logger.name_to_value.get("train/approx_kl")
        if kl is None:
            return
        if kl > 2.0 * self.desired_kl:
            self.lr = max(self.lo, self.lr / 1.5)
        elif kl < 0.5 * self.desired_kl:
            self.lr = min(self.hi, self.lr * 1.5)
        self.rate.value = self.lr
        self.logger.record("train/adaptive_lr", self.lr)

    def _on_step(self):
        return True


class ProgressLine(BaseCallback):
    """One plain line per update in the console: steps done of the total, speed over the last update, finish time."""

    def __init__(self, total):
        super().__init__()
        self.total, self.t0, self.last = int(total), None, None

    def _on_training_start(self):
        import time
        self.start_steps = self.num_timesteps
        self.t0 = self.last = (time.time(), self.num_timesteps)

    def _on_rollout_end(self):
        import time
        now, steps = time.time(), self.num_timesteps
        rate = (steps - self.last[1]) / max(now - self.last[0], 1e-9)
        self.last = (now, steps)
        done = steps - self.start_steps
        left = max(self.total - done, 0) / max(rate, 1e-9)
        eta = time.strftime("%H:%M", time.localtime(now + left))
        print(f">>> {done / 1e6:6.2f}M of {self.total / 1e6:g}M steps ({100 * done / self.total:4.1f}%) · "
              f"{rate:,.0f} steps/s · done ~{eta}", flush=True)

    def _on_step(self):
        return True
