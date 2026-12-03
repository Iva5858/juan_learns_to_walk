"""The reference gait (biped_rl/tasks/locomotion/mdp/reference.py) played open-loop on the simulated robot: no policy,
the servos just follow the walk engine's angles. A gait worth imitating should at least not fall and should go
roughly the commanded way on the nominal robot. Measured servos, the joint-play model, no shoves.

    python scripts/analysis/reference_gait.py                       # each command, 10 s: reached speed, falls
    python scripts/analysis/reference_gait.py --video out/reference.mp4 --command 0.2,0,0
    python scripts/analysis/reference_gait.py --set swing_height=0.035 rewards.reference_sway=0.01   # try settings
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from biped_rl.tasks.locomotion import BipedEnv, EnvConfig  # noqa: E402
from biped_rl.tasks.locomotion.mdp import reference  # noqa: E402

PLAY = "biped_v7_mujoco/mjcf/rl_scene_play.xml"
COMMANDS = ((0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.2, 0.0, 0.0), (0.3, 0.0, 0.0), (0.4, 0.0, 0.0), (-0.1, 0.0, 0.0),
            (0.0, 0.1, 0.0), (0.0, -0.1, 0.0), (0.0, 0.0, 0.5), (0.0, 0.0, -0.5), (0.2, 0.0, 0.4))


def make_env(sets=(), model=PLAY):
    cfg = EnvConfig()
    cfg.robot.model_path = model
    cfg.use_measured_servos()
    cfg.randomization.enabled = False
    cfg.randomization.backlash = (0.0, 0.0)
    cfg.action_filter = 1.0            # the engine's angles go straight to the servos (after the bus delay)
    cfg.action_scale = 1.5
    for kv in sets:
        section, rest = kv.split(".", 1) if "." in kv.split("=")[0] else ("command", kv)
        k, v = rest.split("=")
        setattr(getattr(cfg, section), k, type(getattr(getattr(cfg, section), k))(float(v)))
    return BipedEnv(cfg.to_dict())


def walk(env, vec, seconds=10.0, seed=0, frames=None):
    """Open-loop walk: returns (fell at [s] or None, forward m/s, sideways m/s, turn rad/s)."""
    env.reset(seed=seed, options={"command": vec})
    env.settle_at_home()
    env.start_policy()
    env.episode.next_push = 1e9
    env.set_command(*vec)
    p0, y0, t0 = env.data.qpos[:2].copy(), env.yaw(), env.episode.t
    for _ in range(int(seconds / env.dt)):
        target = reference.pose_now(env)
        _, _, term, _, _ = env.step((target - env.robot.home_joint) / env.action_scale)
        if frames is not None:
            frames.append(env.render())
        if term:
            break
    dt = max(env.episode.t - t0, env.dt)
    fwd, side = env.moved_since(p0, y0)[:2]
    return (dt if term else None), fwd / dt, side / dt, (env.yaw() - y0) / dt


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--command", help="one command vx,vy,wz instead of the set")
    p.add_argument("--set", nargs="*", default=[], help="settings, e.g. swing_height=0.035 rewards.x=1 (default section: command)")
    p.add_argument("--video", help="write a clip of the (first) command here")
    p.add_argument("--no-play", action="store_true", help="the model without joint play")
    p.add_argument("--seconds", type=float, default=10.0)
    a = p.parse_args()
    env = make_env(a.set, "biped_v7_mujoco/mjcf/rl_scene.xml" if a.no_play else PLAY)
    cmds = [tuple(float(v) for v in a.command.split(","))] if a.command else COMMANDS
    fell_n = 0
    for vec in cmds:
        frames = [] if a.video else None
        fell, vx, vy, wz = walk(env, vec, a.seconds, frames=frames)
        fell_n += fell is not None
        print(f"  command {vec[0]:+.2f} {vec[1]:+.2f} {vec[2]:+.2f} -> {vx:+.3f} m/s fwd {vy:+.3f} side {wz:+.2f} rad/s turn  "
              + (f"FELL at {fell:.1f} s" if fell else "up"), flush=True)
        if a.video:
            import imageio
            imageio.mimsave(a.video, frames[::2], fps=round(1 / env.dt / 2))
            print(f"  -> {a.video}")
            break
    print(f"fell {fell_n}/{len(cmds)}")


if __name__ == "__main__":
    main()
