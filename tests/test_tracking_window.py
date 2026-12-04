"""tracking_window_s: the speed tracking compares with the command is averaged over one stride."""
import numpy as np

from biped_rl.tasks.locomotion import BipedEnv, EnvConfig
from biped_rl.tasks.locomotion.mdp import rewards


def run(window, steps=60):
    cfg = EnvConfig()
    cfg.randomization.enabled = False
    cfg.rewards.tracking_window_s = window
    env = BipedEnv(cfg.to_dict())
    env.reset(seed=0)
    env.set_command(0.0, 0.0, 0.0)   # no turn: the target heading stays put
    seen, orig = [], rewards.compute
    rewards.compute = lambda e, s: (seen.append((s.vx, s.vy, s.trk_vx, s.trk_vy, e.data.qpos[0:2].copy())), orig(e, s))[1]
    try:
        rng = np.random.default_rng(0)
        for _ in range(steps):
            _, _, term, _, _ = env.step(rng.uniform(-0.3, 0.3, env.nu))
            if term:
                break
    finally:
        rewards.compute = orig
    return env, seen


def test_off_is_the_per_step_speed():
    assert EnvConfig().rewards.tracking_window_s == 0.0
    _, seen = run(0.0)
    assert all(vx == tvx and vy == tvy for vx, vy, tvx, tvy, _ in seen)


def test_on_is_the_average_over_the_window():
    env, seen = run(0.2)
    n = round(0.2 / env.dt)
    assert len(seen) > n + 1
    vx = np.array([s[0] for s in seen])
    vy = np.array([s[1] for s in seen])
    # the target heading stays put, so the window average is the mean of the per-step speeds
    assert np.isclose(seen[-1][2], vx[-n:].mean(), atol=1e-9)
    assert np.isclose(seen[-1][3], vy[-n:].mean(), atol=1e-9)
