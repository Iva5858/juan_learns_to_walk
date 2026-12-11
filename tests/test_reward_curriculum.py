"""reward_mode "sum", low_speed, the penalty curriculum (k_c), min_command and the adaptive learning rate."""
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from biped_rl.tasks.locomotion import BipedEnv, EnvConfig
from biped_rl.tasks.locomotion.mdp import commands, curriculums, rewards
from biped_rl.training.callbacks import AdaptiveLR, _Rate


def make_env(**reward):
    cfg = EnvConfig()
    cfg.randomization.enabled = False
    for k, v in reward.items():
        setattr(cfg.rewards, k, v)
    env = BipedEnv(cfg.to_dict())
    env.reset(seed=0)
    return env


def test_new_settings_are_off_by_default():
    cfg = EnvConfig()
    assert cfg.rewards.reward_mode == "product" and cfg.rewards.low_speed == 0.0
    assert cfg.rewards.penalty_curriculum == () and cfg.command.min_command == 0.0


def test_penalty_factor_starts_at_k0_and_reaches_09_on_schedule():
    env = make_env(penalty_curriculum=(0.3, 1000))
    vals = []
    for n in (0, 500, 1000, 5000):
        env.curriculum.penalty_steps = n
        vals.append(curriculums.penalty_factor(env))
    assert vals[0] == pytest.approx(0.3) and vals[2] == pytest.approx(0.9, abs=1e-6)
    assert vals == sorted(vals) and vals[-1] < 1.0
    env.cfg.rewards.penalty_curriculum = ()
    assert curriculums.penalty_factor(env) == 1.0


def test_penalty_steps_count_and_carry_over():
    env = make_env(penalty_curriculum=(0.3, 1000))
    for _ in range(5):
        env.step(np.zeros(env.nu))
    assert env.curriculum.penalty_steps == 5
    other = make_env(penalty_curriculum=(0.3, 1000))
    other.set_curriculum_state(env.curriculum_state())
    assert other.curriculum.penalty_steps == 5


def terms(env):
    seen, orig = [], rewards.compute
    rewards.compute = lambda e, s: (lambda out: (seen.append((s, out)), out)[1])(orig(e, s))
    try:
        env.step(np.zeros(env.nu))
    finally:
        rewards.compute = orig
    return seen[-1]


def test_sum_mode_pays_gait_terms_without_tracking_and_not_when_standing():
    env = make_env(reward_mode="sum", feet_clearance=0.3)
    env.set_command(0.3, 0.0, 0.0)          # standing still at a walk command: tracking ~0
    s, (_, task, _, _) = terms(env)
    assert task["tracking_vel"] == pytest.approx(env.cfg.rewards.tracking_vel * s.tracking)
    assert task["heading"] > 0.5 * env.cfg.rewards.heading   # not scaled down by the poor tracking
    env.command.standing = True
    s, (_, task, _, _) = terms(env)
    assert all(task[k] == 0.0 for k in rewards.STEPPING_TERMS)


def test_low_speed_bands():
    env = make_env(low_speed=0.5)
    env.command.standing = False
    s = lambda vx, vy=0.0, cmd=(0.2, 0.0, 0.0): SimpleNamespace(vx=vx, vy=vy, cmd=cmd)
    w = env.cfg.rewards
    assert rewards.low_speed(env, s(-0.05), w) == -1.0          # wrong way: -2 x 0.5
    assert rewards.low_speed(env, s(0.05), w) == -0.5           # below half
    assert rewards.low_speed(env, s(0.2), w) == pytest.approx(0.6)   # within the band: 1.2 x 0.5
    assert rewards.low_speed(env, s(0.13), w) == 0.0            # between half and 0.8
    assert rewards.low_speed(env, s(0.0, 0.1, (0.0, 0.1, 0.0)), w) == pytest.approx(0.6)   # sideways too
    assert rewards.low_speed(env, s(0.0, cmd=(0.01, 0.0, 0.0)), w) == 0.0   # tiny command: off


def test_min_command_raises_slow_walking_commands():
    env = make_env()
    env.cfg.command.min_command = 0.05
    for seed in range(200):
        env.np_random = np.random.default_rng(seed)
        commands.sample(env)
        speed = np.hypot(*env.command.vec[:2])
        assert env.command.standing or speed == 0.0 or speed >= 0.05 - 1e-12


def test_adaptive_lr_follows_the_kl_and_saves():
    cb = AdaptiveLR(0.01)
    logger = SimpleNamespace(name_to_value={}, record=lambda *a, **k: None)
    cb.model = SimpleNamespace(lr_schedule=lambda _: 1e-3, logger=logger)
    cb.__dict__["logger"] = logger
    cb._on_training_start()
    logger.name_to_value["train/approx_kl"] = 0.05
    cb._on_rollout_start()
    assert cb.model.lr_schedule(0.5) == pytest.approx(1e-3 / 1.5)
    logger.name_to_value["train/approx_kl"] = 0.001
    cb._on_rollout_start()
    assert cb.model.lr_schedule(0.5) == pytest.approx(1e-3)
    assert pickle.loads(pickle.dumps(cb.model.lr_schedule))(0.0) == pytest.approx(1e-3)
    assert isinstance(cb.model.lr_schedule, _Rate)


def test_standing_check_skipped_below_stand_check_from():
    cfg = EnvConfig()
    r = cfg.randomization
    r.enabled, r.physics_curriculum, r.reject_unstandable, r.stand_check_from = True, True, 20, 0.1
    env = BipedEnv(cfg.to_dict())
    calls = []
    env.can_stand = lambda seconds: calls.append(seconds) or True
    env.curriculum.difficulty = 0.0
    env.reset(seed=0)
    assert calls == []
    env.curriculum.difficulty = 0.5
    env.reset(seed=1)
    assert len(calls) == 1
    assert EnvConfig().randomization.stand_check_from == 0.0


def test_stepping_mode_keeps_heading_and_rhythm_tied_to_the_speed():
    env = make_env(reward_mode="stepping", feet_clearance=0.3)
    env.set_command(0.3, 0.0, 0.0)          # standing still at a walk command: tracking ~0
    s, (_, task, _, _) = terms(env)
    for k in ("tracking_vel", "heading", "tracking_lat_yaw", "gait_contact"):
        assert task[k] <= s.tracking * max(getattr(env.cfg.rewards, k), 1e-9) * 1.0001 + 1e-12
    assert s.tracking < 0.2 and task["heading"] < 0.2 * env.cfg.rewards.heading


def test_clip_negative_keeps_each_step_at_zero_or_above():
    env = make_env(reward_mode="stepping", low_speed=5.0, clip_negative=True)
    env.set_command(0.3, 0.0, 0.0)          # standing at a walk command: low_speed -5, tracking ~0
    _, (reward, task, _, _) = terms(env)
    assert task["low_speed"] < 0 and reward == 0.0
    assert EnvConfig().rewards.clip_negative is False
