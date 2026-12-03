"""Check every gesture (robot/gestures.py) on the simulated Juan before it runs on the robot: played
from home with the measured real servos (EnvConfig.use_measured_servos) on the model with joint play,
nominal and randomized physics. Randomized robots that can't hold home for STAND_S are left out (and
counted), as in the walking tests: with joint play some can't stand at all.

    python scripts/check_gestures.py                 # all gestures, table + verdicts
    python scripts/check_gestures.py --video         # also out/gestures/<name>.mp4 (nominal robot)
    python scripts/check_gestures.py happy_bounce    # just one
    python scripts/check_gestures.py --as-designed   # the keyframes before fitting (gestures.DESIGNED)
    python scripts/check_gestures.py --model juan/rl_robot.xml   # another model

Passes when: never falls, servo torque under 90% of stall, and the torso tilts at most MAX_TILT from where
it rests at home (with joint play the robot rests on its heels, ~10 deg back in sim).
"""
import argparse

import mujoco
import numpy as np

from biped_rl.robots import PROJECT
from biped_rl.tasks.locomotion import BipedEnv, EnvConfig
from robot import gestures as G
from robot.joints import NAMES

MAX_TILT, MAX_TORQUE = 35.0, 0.9      # deg from the resting tilt (the fitted bows reach ~32); x stall
PLAY = "biped_v7_mujoco/mjcf/rl_scene_play.xml"
STAND_S = 6.0


def play(cfg, keys, seed, video=None):
    env = BipedEnv(cfg.to_dict(), render_mode="rgb_array" if video else None, width=480, height=360)
    env.reset(seed=seed)
    env.settle_at_home()
    sv, m, d = env.servo, env.model, env.data
    slack = sv.backlash if sv.backlash.any() else None
    tilt = peak_tau = peak_speed = 0.0
    fell = False
    imgs = []
    rest = None
    home = [env.robot.home_joint] * 25        # settle onto the heels first: the tilt counts from there
    targets = home + [np.radians([f[n] for n in NAMES]) for f in G.frames(keys)] + [env.robot.home_joint] * 50
    for i, target in enumerate(targets):
        env.episode.target = np.clip(target, env.robot.joint_lo, env.robot.joint_hi)
        for _ in range(env.frame_skip):
            qd, tau, tau_c = env.servo_torque(env.episode.target, slack, 1.0 / sv.speed)
            env.drive(tau_c, qd)
            mujoco.mj_step(m, d)
            peak_tau = max(peak_tau, float(np.max(np.abs(tau_c) / sv.stall)))
            peak_speed = max(peak_speed, float(np.max(np.abs(qd) / sv.speed)))
        g = env.gravity_body()
        if i == len(home) - 1:
            rest = g.copy()
        if rest is not None:
            tilt = max(tilt, float(np.degrees(np.arccos(np.clip(np.dot(g, rest), -1, 1)))))
        if env.non_foot_ground_contact() or g[2] > -0.6:
            fell = True
            break
        if video is not None:
            imgs.append(env.render())
    if video is not None and imgs:
        import imageio
        video.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(video, imgs, fps=G.CONTROL_HZ)
    return fell, tilt, peak_tau, peak_speed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="*")
    p.add_argument("--video", action="store_true")
    p.add_argument("--seeds", type=int, default=6)
    p.add_argument("--model", default=PLAY, help=f"model XML (default {PLAY})")
    p.add_argument("--as-designed", action="store_true", help="the keyframes before fitting to joint play")
    a = p.parse_args()
    base = EnvConfig().use_measured_servos()
    base.robot.model_path = a.model
    if "play" in a.model:
        base.randomization.backlash = (0.0, 0.0)   # the model's play joints are the slack
    base.randomization.push_velocity = 0.0
    base.randomization.physics_curriculum = False
    library = G.DESIGNED if a.as_designed else G.ALL
    names = a.names or list(library)
    rand = EnvConfig.from_dict(base.to_dict())
    rand.randomization.enabled = True
    seeds = [s for s in range(a.seeds + 6) if not play(rand, [(STAND_S, G.HOME, "smooth")], s)[0]][:a.seeds]
    print(f"randomized robots that hold home {STAND_S:.0f} s: seeds {seeds}")
    print(f"{'gesture':14s} {'s':>4s}  {'falls':>6s} {'max tilt':>9s} {'torque/stall':>12s} {'speed/max':>9s}  verdict")
    ok_all = True
    for name in names:
        label, _, _, keys = library[name]
        results = []
        for physics in ("nominal", "randomized"):
            cfg = EnvConfig.from_dict(base.to_dict())
            cfg.randomization.enabled = physics == "randomized"
            for seed in ([0] if physics == "nominal" else seeds):
                video = PROJECT / "out" / "gestures" / f"{name}.mp4" if a.video and physics == "nominal" else None
                results.append(play(cfg, keys, seed, video))
        falls = sum(r[0] for r in results)
        tilt = max(r[1] for r in results)
        tau = max(r[2] for r in results)
        speed = max(r[3] for r in results)
        ok = falls == 0 and tilt < G.MAX_TILT.get(name, MAX_TILT) and tau < MAX_TORQUE
        risky = not ok and name in G.RISKY and not results[0][0] and tau < MAX_TORQUE   # nominal robot up: offered with a warning
        ok_all &= ok or risky
        print(f"{name:14s} {G.duration(keys):4.1f}  {falls:>3d}/{len(results):<2d} {tilt:8.1f}° {tau:12.2f} {speed:9.2f}  "
              f"{'OK' if ok else 'RISKY (nominal up)' if risky else 'NOT SAFE'}")
    raise SystemExit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
