"""Getting up, then the walking policy takes over: does the robot end up standing? On randomized robots
(the walking runs' physics randomization) from varied lying poses. Per robot: the getup policy runs until
it has stood on its feet for --stand-for s (or its 8 s run out); the walking policy then takes over the
same robot (same masses, friction, servos, sensor biases), commanded to stand, for --hold s, optionally
with a shove of --shove m/s at 2 s.

    python scripts/analysis/getup_handover.py runs/getup/juan_getup_8_best runs/v7/juan_v7_24_speed
    python scripts/analysis/getup_handover.py runs/getup/juan_getup_9 runs/v7/juan_v7_25_stand --seeds 50 --video out/handover

Prints the share of robots that got up, that the walker then kept standing, the time to stand, and how
each failure happened.
"""
import argparse
import copy
import json
from pathlib import Path

import imageio
import mujoco
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from biped_rl.runs import load_policy, physics_run
from biped_rl.tasks.getup import GetUpEnv, config
from biped_rl.tasks.locomotion import BipedEnv, EnvConfig
from robot.walker import UP_HOLD_S, UP_RATE, UP_TILT_DEG  # the robot's own "up" check (--robot-check)

MODEL_FIELDS = ("body_mass", "body_inertia", "body_ipos", "geom_friction", "dof_armature", "dof_frictionloss")


def take_over(g, w):
    """Put walking env `w` in getup env `g`'s exact situation: the same robot and the same moment."""
    for f in MODEL_FIELDS:
        getattr(w.model, f)[:] = getattr(g.model, f)
    w.model.opt.gravity[:] = g.model.opt.gravity
    w.servo, w.domain = copy.deepcopy(g.servo), copy.deepcopy(g.domain)
    w.data.qpos[:], w.data.qvel[:] = g.data.qpos, g.data.qvel
    mujoco.mj_forward(w.model, w.data)
    return w.start_policy({"stand": True})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("getup")
    p.add_argument("walker")
    p.add_argument("--seeds", type=int, default=30)
    p.add_argument("--physics-from", default=physics_run(), help="physics randomization (default runs/v7/juan_v7_13_straight, "
                   "else checkpoints/juan_v7_13_straight; '' = nominal robot)")
    p.add_argument("--side-deg", type=float, default=90.0)
    p.add_argument("--joint-rad", type=float, default=0.5)
    p.add_argument("--stand-for", type=float, default=0.5, help="s on its feet before the walker takes over")
    p.add_argument("--at-idle", action="store_true", help="hand over when getup reaches idle (tasks/getup.py) instead")
    p.add_argument("--robot-check", type=float, metavar="TIMEOUT_S",
                   help="hand over as the robot does (robot/walker.py): torso within UP_TILT_DEG and turning under UP_RATE for "
                        "UP_HOLD_S; not up within TIMEOUT_S (the robot: GETUP_TIMEOUT_S, 6) counts as never stood up")
    p.add_argument("--json", help="save the counts and the wear numbers to this file")
    p.add_argument("--hold", type=float, default=5.0, help="s the walker must keep it standing")
    p.add_argument("--shove", type=float, default=0.0, help="m/s shove 2 s after the handover, random direction")
    p.add_argument("--video", help="folder for videos of the first 4 robots")
    a = p.parse_args()

    gdir = Path(a.getup)
    saved = json.loads((gdir / "getup.json").read_text())
    weights = saved["weights"]
    start = {"side_deg": a.side_deg, "joint_rad": a.joint_rad, "any_heading": True,
             "knee_min_deg": saved.get("start", {}).get("knee_min_deg")}   # the run's own knee limit, if any
    render = {"render_mode": "rgb_array", "width": 320, "height": 240} if a.video else {}
    gcfg = config(8.0, a.physics_from or None)
    run_cfg = json.loads((gdir / "config.json").read_text())
    gcfg.robot.model_path = run_cfg["robot"]["model_path"]   # the getup run's model
    for k in ("backlash", "joint_play_scale"):   # and its joint slack (the play model has its own: no extra backlash)
        if k in run_cfg["randomization"]:
            v = run_cfg["randomization"][k]
            setattr(gcfg.randomization, k, tuple(v) if isinstance(v, list) else v)
    g = GetUpEnv(gcfg.to_dict(), weights, start, **render)
    gm = PPO.load(gdir / "final_model", device="cpu")
    gn = VecNormalize.load(str(gdir / "vecnormalize.pkl"), DummyVecEnv([lambda: g]))
    gn.training = False
    wc = EnvConfig.load(a.walker)
    wc.use_measured_servos()
    wc.randomization.push_velocity = 0.0
    wm, wn = load_policy(a.walker, wc)
    w = BipedEnv(wc.to_dict(), **render)
    if a.video:
        Path(a.video).mkdir(parents=True, exist_ok=True)

    got_up, kept, times, fails = 0, 0, [], {}
    wear = {"load": [], "reversals": [], "torque": 0.0, "impact": 0.0}   # servo wear while getting up, all robots
    for seed in range(a.seeds):
        frames = []
        obs, _ = g.reset(seed=seed)
        handed, up_for = None, 0.0
        steps = g._max_steps if a.robot_check is None else int(max(a.robot_check, 0.1) / g.dt)
        if a.robot_check is not None:
            g._max_steps = max(g._max_steps, steps + 1)
        for i in range(steps):
            obs, _, _, _, info = g.step(gm.predict(gn.normalize_obs(obs), deterministic=True)[0])
            wear["load"].append(info["load_fraction"])
            wear["reversals"].append(info["joint_reversals"] / g.dt)
            wear["torque"] = max(wear["torque"], info["peak_torque_stall"])
            wear["impact"] = max(wear["impact"], info["peak_force_bw"])
            if a.video and seed < 4 and i % 2:
                frames.append(g.render())
            if a.robot_check is not None:
                gb = g.gravity_body()
                tilt = np.degrees(np.arccos(np.clip(-gb[2], -1.0, 1.0)))
                rate = np.linalg.norm((g.root_rot().T @ g.data.qvel[3:6])[:2])
                up_for = up_for + g.dt if (tilt < UP_TILT_DEG and rate < UP_RATE) else 0.0
                done = up_for >= UP_HOLD_S
            else:
                done = (getattr(g.episode, "idle_for", 0.0) >= 0.5) if a.at_idle else g.episode.stood_for >= a.stand_for
            if done:
                handed = (i + 1) * g.dt
                break
        if handed is None:
            fails["never stood up"] = fails.get("never stood up", 0) + 1
            outcome = "never stood up"
        else:
            got_up += 1
            times.append(handed)
            w.reset(seed=seed)
            wobs = take_over(g, w)
            fell = None
            for k in range(int(a.hold / w.dt)):
                if a.shove and k == int(2.0 / w.dt):
                    ang = w.np_random.uniform(-np.pi, np.pi)
                    w.data.qvel[0:2] += a.shove * np.array([np.cos(ang), np.sin(ang)])
                    w.episode.last_push = w.episode.t
                wobs, _, term, _, _ = w.step(wm.predict(wn.normalize_obs(wobs), deterministic=True)[0])
                if a.video and seed < 4 and k % 2:
                    frames.append(w.render())
                if term:
                    fell = (k + 1) * w.dt
                    break
            if fell is None:
                kept += 1
                outcome = f"up at {handed:.1f} s, kept standing"
            else:
                key = "walker fell in its first 0.5 s" if fell < 0.5 else "walker fell later"
                fails[key] = fails.get(key, 0) + 1
                outcome = f"up at {handed:.1f} s, walker fell after {fell:.1f} s"
        print(f"robot {seed:3d}: {outcome}", flush=True)
        if a.video and seed < 4 and frames:
            imageio.mimsave(Path(a.video) / f"robot{seed}.mp4", frames, fps=25, macro_block_size=1)

    n = a.seeds
    load, rev = float(np.mean(wear["load"])), float(np.mean(wear["reversals"]))
    print(f"\n{gdir.name} wear while getting up: load {load:.3f}  reversals {rev:.1f}/s  peak torque "
          f"{wear['torque']:.2f}x stall  peak impact {wear['impact']:.1f}x body weight")
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps({"got_up": got_up, "kept": kept, "seeds": n, "fails": fails, "load": load,
                                            "reversals_per_s": rev, "peak_torque": wear["torque"],
                                            "peak_impact": wear["impact"]}, indent=2))
    print(f"{gdir.name} -> {Path(a.walker).name}: got up {got_up}/{n}, then kept standing {kept}/{n} "
          f"({100 * kept / n:.0f}%); time to standing (incl. {a.stand_for} s on its feet) median "
          f"{np.median(times) if times else float('nan'):.2f} s; failures {fails}")


if __name__ == "__main__":
    main()
