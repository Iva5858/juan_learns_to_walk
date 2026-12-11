"""Film checkpoints the way training runs them: WITH the exploration noise (training's clips show the policy's mean
action, which early in a run is "stand still" while every training episode flails and falls). One video per
checkpoint, 2x2: forward, backward, sideways, turning, each captioned with the command, the distance moved and any
fall; the same 4 robots as in training at that point (nominal physics here, the run's servo model and delay).

    python scripts/analysis/training_clips.py runs/v13/juan_v13_move                 # every checkpoint not filmed yet
    python scripts/analysis/training_clips.py runs/v13/juan_v13_move --watch         # and keep filming new ones
    python scripts/analysis/training_clips.py runs/v13/juan_v13_move --mean          # without the noise (as training's)

Videos: <run>/videos_noisy/step_<N>k.mp4 (and latest.mp4). Single process: fine next to a training run.
"""
import argparse
import re
import time
from pathlib import Path

import cv2
import imageio
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from biped_rl.tasks.locomotion import BipedEnv, EnvConfig

SECONDS = 8.0


def commands(cfg):
    c = cfg.command
    fwd = min(0.3, c.speed_range[1] or 0.3)
    side = max(abs(c.lateral_range[0]), abs(c.lateral_range[1])) or 0.15
    back = c.backward_speed or 0.15
    turn = max(abs(c.yaw_rate_range[0]), abs(c.yaw_rate_range[1])) or 0.5
    return [("forward", (fwd, 0.0, 0.0)), ("backward", (-min(back, 0.3), 0.0, 0.0)),
            ("sideways left", (0.0, min(side, 0.3), 0.0)), ("turn left", (0.0, 0.0, turn))]


def film(model, norm, cfg, label, command, deterministic, size=(240, 320)):
    env = BipedEnv(cfg, render_mode="rgb_array", height=size[0], width=size[1])
    obs, _ = env.reset(seed=0, options={"command": tuple(command)})
    xy0, yaw0 = env.data.qpos[:2].copy(), env.yaw()
    frames, fell, steps = [], None, int(SECONDS / env.dt)
    for i in range(steps):
        action, _ = model.predict(norm.normalize_obs(obs), deterministic=deterministic)
        obs, _, term, trunc, _ = env.step(action)
        if i % 2:
            frames.append(env.render())
        if term:
            fell = env.episode.t
            break
    c, s = np.cos(yaw0), np.sin(yaw0)
    d = env.data.qpos[:2] - xy0
    fwd, left = c * d[0] + s * d[1], -s * d[0] + c * d[1]
    turned = np.degrees(np.unwrap([yaw0, env.yaw()])[1] - yaw0)
    env.close()
    moved = f"turned {turned:+.0f} deg" if command[2] else f"fwd {fwd:+.2f} m  left {left:+.2f} m"
    text = [f"{label} {max(map(abs, command)):.2f}", moved + ("" if fell is None else f"  FELL at {fell:.1f} s")]
    out = []
    for f in frames:
        f = f.copy()
        cv2.rectangle(f, (0, 0), (f.shape[1], 42), (0, 0, 0), -1)
        for k, line in enumerate(text):
            cv2.putText(f, line, (6, 16 + 18 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        out.append(f)
    return out, (fwd, left, turned, fell)


def grid(clips):
    n = max(len(c) for c in clips)
    clips = [c + [c[-1]] * (n - len(c)) for c in clips]  # a clip that ended early holds its last frame
    return [np.vstack([np.hstack([clips[0][i], clips[1][i]]), np.hstack([clips[2][i], clips[3][i]])]) for i in range(n)]


def film_checkpoint(run, zip_path, deterministic):
    steps = int(re.search(r"_(\d+)_steps", zip_path.name).group(1))
    pkl = zip_path.with_name(zip_path.name.replace("rl_model_", "rl_model_vecnormalize_").replace(".zip", ".pkl"))
    cfg = EnvConfig.load(run)
    cfg.randomization.enabled = False   # nominal physics; servo model and delay as the run trains them
    model = PPO.load(zip_path, device="cpu")
    norm = VecNormalize.load(str(pkl), DummyVecEnv([lambda: BipedEnv(cfg.to_dict())]))
    norm.training, norm.norm_reward = False, False
    clips, results = [], []
    for label, command in commands(cfg):
        frames, res = film(model, norm, EnvConfig.from_dict(cfg.to_dict()), label, command, deterministic)
        clips.append(frames)
        results.append(res)
    out = Path(run) / ("videos_mean" if deterministic else "videos_noisy")
    out.mkdir(exist_ok=True)
    frames = grid(clips)
    imageio.mimsave(out / f"step_{steps // 1000:06d}k.mp4", frames, fps=25)
    imageio.mimsave(out / "latest.mp4", frames, fps=25)
    print(f"{steps / 1e6:6.2f}M: " + " | ".join(
        f"{lab} " + (f"{r[2]:+.0f} deg" if cmd[2] else f"{r[0]:+.2f}/{r[1]:+.2f} m") + (" fell" if r[3] else "")
        for (lab, cmd), r in zip(commands(cfg), results)) + f"  -> {out / f'step_{steps // 1000:06d}k.mp4'}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run")
    p.add_argument("--watch", action="store_true", help="keep filming new checkpoints as they appear")
    p.add_argument("--mean", action="store_true", help="the policy's mean action, without the training noise")
    a = p.parse_args()
    run, done = Path(a.run), set()
    out = run / ("videos_mean" if a.mean else "videos_noisy")
    if out.exists():
        done = {int(m.group(1)) for f in out.glob("step_*k.mp4") if (m := re.search(r"step_(\d+)k", f.name))}
    while True:
        for z in sorted((run / "checkpoints").glob("rl_model_*_steps.zip"), key=lambda f: int(re.search(r"_(\d+)_", f.name).group(1))):
            k = int(re.search(r"_(\d+)_steps", z.name).group(1)) // 1000
            if k not in done:
                film_checkpoint(run, z, a.mean)
                done.add(k)
        if not a.watch:
            break
        time.sleep(20)


if __name__ == "__main__":
    main()
