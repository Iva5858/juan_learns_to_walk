"""Joint play: a passive hinge with the free gap after each servo joint (scripts/model/add_joint_play.py)."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from biped_rl.tasks.locomotion import BipedEnv, EnvConfig

ROOT = Path(__file__).resolve().parents[1]
PLAY_SCENE = ROOT / "biped_v7_mujoco/mjcf/rl_scene_play.xml"
spec = importlib.util.spec_from_file_location("add_joint_play", ROOT / "scripts/model/add_joint_play.py")
add_joint_play = importlib.util.module_from_spec(spec)
spec.loader.exec_module(add_joint_play)

pytestmark = pytest.mark.skipif(not (ROOT / "biped_v7_mujoco/mjcf/rl_robot.xml").exists(), reason="no biped_v7 model")


def play_env(scale=(), randomize=False):
    cfg = EnvConfig()
    cfg.robot.model_path = str(PLAY_SCENE)
    cfg.randomization.enabled = randomize
    cfg.randomization.backlash = (0.0, 0.0)
    cfg.randomization.joint_play_scale = scale
    return BipedEnv(cfg.to_dict())


@pytest.fixture(scope="module", autouse=True)
def play_model():
    add_joint_play.main()


def test_generated_model_has_one_play_joint_per_servo_and_a_matching_home_key():
    xml = (ROOT / "biped_v7_mujoco/mjcf/rl_robot.xml").read_text()
    out = add_joint_play.add_play(xml)
    for name in add_joint_play.GAP_DEG:
        assert f'name="{name}_play"' in out
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(PLAY_SCENE))
    assert m.nu == 8 and m.nq == 7 + 16 and m.key("home").qpos.size == m.nq
    rng = m.jnt_range[m.joint("left_knee_play").id]
    assert np.allclose(rng, np.radians([-3.5, 3.5]), atol=1e-6)   # 7 deg measured: +-half


def test_policy_reads_the_servo_shaft_and_the_link_hangs_in_the_gap():
    env = play_env()
    env.reset(seed=0)
    env.settle_at_home()
    m, d, robot = env.model, env.data, env.robot
    assert robot.play_jnt.size == 8 and robot.qpos_idx.size == 8
    play_q = d.qpos[m.jnt_qposadr[robot.play_jnt]]
    lim = m.jnt_range[robot.play_jnt][:, 1]
    assert np.all(np.abs(play_q) <= lim + 0.025)                    # inside the gap: the soft stop gives ~1 deg more
    assert np.any(np.abs(play_q) > 0.5 * lim)                       # the crouch's load takes some of it up
    obs = env.start_policy()
    nu = env.nu
    seen = obs[6:6 + nu] + robot.home_joint                          # oldest frame's joint angles
    shaft = d.qpos[robot.qpos_idx]
    assert np.allclose(seen, shaft, atol=0.02)                      # the servo's own angle, not the link's


def test_gap_randomization_scales_each_joint_and_nominal_restores_it():
    env = play_env(scale=(0.5, 1.5), randomize=True)
    nominal = env.robot.nominal["play_range"].copy()
    env.curriculum.difficulty = 1.0
    env.reset(seed=3)
    ratio = env.model.jnt_range[env.robot.play_jnt][:, 1] / nominal[:, 1]
    assert np.all((ratio >= 0.5 - 1e-9) & (ratio <= 1.5 + 1e-9)) and np.ptp(ratio) > 0.05
    env.cfg.randomization.enabled = False
    env.reset(seed=3)
    assert np.allclose(env.model.jnt_range[env.robot.play_jnt], nominal)


def test_models_without_play_are_unchanged():
    env = BipedEnv(EnvConfig().to_dict())
    env.reset(seed=0)
    assert env.robot.play_jnt.size == 0


def test_reject_unstandable_draws_only_robots_that_hold_home():
    cfg = EnvConfig()
    cfg.robot.model_path = str(PLAY_SCENE)
    cfg.randomization.backlash = (0.0, 0.0)
    cfg.randomization.joint_play_scale = (0.5, 1.5)
    cfg.randomization.physics_curriculum = False
    plain = BipedEnv(cfg.to_dict())
    cfg.randomization.reject_unstandable = 20
    picky = BipedEnv(cfg.to_dict())
    fallers = 0
    for seed in range(8):
        plain.reset(seed=seed)
        fallers += not plain.can_stand()
        picky.reset(seed=seed)
        assert picky.can_stand()                     # every robot it trains on can at least stand
    assert fallers > 0                               # (some plain full-strength draws with play cannot)


def test_stand_check_s_sets_how_long_the_standing_check_holds(monkeypatch):
    cfg = EnvConfig()
    cfg.robot.model_path = str(PLAY_SCENE)
    cfg.randomization.backlash = (0.0, 0.0)
    cfg.randomization.joint_play_scale = (0.5, 1.5)
    cfg.randomization.reject_unstandable = 3
    cfg.randomization.stand_check_s = 5.0
    env = BipedEnv(cfg.to_dict())
    asked = []
    monkeypatch.setattr(env, "can_stand", lambda seconds=1.5: asked.append(seconds) or True)
    env.reset(seed=0)
    assert asked == [5.0]


def test_com_bias_shifts_the_torso_every_episode_and_is_off_by_default():
    """RandomizationConfig.com_bias: one robot's off-centre weight, at any difficulty (Juan stands ~3 deg right)."""
    import numpy as np

    from biped_rl.tasks.locomotion import BipedEnv, EnvConfig
    assert EnvConfig().randomization.com_bias == ()
    cfg = EnvConfig()
    cfg.randomization.com_offset = 0.0
    cfg.randomization.com_bias = (0.0, -0.02, 0.0)
    env = BipedEnv(cfg.to_dict())
    env.curriculum.difficulty = 0.0
    env.reset(seed=0)
    root = env.robot.root
    assert np.allclose(env.model.body_ipos[root] - env.robot.nominal["ipos"][root], (0.0, -0.02, 0.0))
