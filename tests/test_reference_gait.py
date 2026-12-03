"""The reference gait (mdp/reference.py) and the imitation reward (RewardWeights.ref_joints)."""
import numpy as np

from biped_rl.tasks.locomotion import BipedEnv, EnvConfig
from biped_rl.tasks.locomotion.mdp import reference, rewards

HOME = np.array([0.0, -0.4, 0.8, -0.4, 0.0, -0.4, 0.8, -0.4])


def ankle(q):
    return np.array([reference.fk(q[1], q[2]), reference.fk(q[5], q[6])])


def test_ik_inverts_fk():
    for x, z in ((0.0, -0.18), (0.04, -0.17), (-0.05, -0.16)):
        assert np.allclose(reference.fk(*reference.ik(x, z)), (x, z), atol=1e-9)


def test_standing_command_is_home_and_soles_stay_flat():
    env = BipedEnv(EnvConfig().to_dict())
    env.reset(seed=0, options={"stand": True})
    assert np.allclose(reference.pose_now(env), env.robot.home_joint)
    for ph in np.linspace(0, 1, 9):
        q = reference.pose(ph, (0.2, 0.0, 0.0), 0.8, 0.45, 0.025, HOME, sway=0.01)
        assert np.allclose(q[1] + q[2] + q[3], 0.0) and np.allclose(q[5] + q[6] + q[7], 0.0)


def test_swing_foot_lifts_and_moves_forward_while_the_stance_foot_slides_back():
    z_home = reference.fk(-0.4, 0.8)[1]
    mid_left_swing = reference.pose(0.225, (0.2, 0.0, 0.0), 0.8, 0.45, 0.025, HOME)
    (lx, lz), (rx, rz) = ankle(mid_left_swing)
    assert np.isclose(lz - z_home, 0.025) and np.isclose(rz, z_home)
    a = ankle(reference.pose(0.10, (0.2, 0.0, 0.0), 0.8, 0.45, 0.025, HOME))
    b = ankle(reference.pose(0.30, (0.2, 0.0, 0.0), 0.8, 0.45, 0.025, HOME))
    assert b[0, 0] > a[0, 0] and b[1, 0] < a[1, 0]            # left swings forward, right (stance) slides back
    stride = 0.2 * 0.55 * 0.8                                  # speed x stance time
    xs = [ankle(reference.pose(p, (0.2, 0.0, 0.0), 0.8, 0.45, 0.025, HOME))[0, 0] for p in np.linspace(0, 1, 201)]
    assert np.isclose(max(xs) - min(xs), stride, rtol=0.02)


def test_turning_left_lengthens_the_right_stride():
    def stride(leg, vec):
        xs = [ankle(reference.pose(p, vec, 0.8, 0.45, 0.025, HOME))[leg, 0] for p in np.linspace(0, 1, 101)]
        return max(xs) - min(xs)
    assert stride(1, (0.1, 0.0, 0.5)) > stride(0, (0.1, 0.0, 0.5))


def test_imitation_reward_is_off_by_default_and_pays_most_on_the_reference():
    cfg = EnvConfig()
    env = BipedEnv(cfg.to_dict())
    env.reset(seed=0, options={"command": (0.2, 0.0, 0.0)})
    s = type("S", (), {"q": reference.pose_now(env)})()
    assert rewards.ref_joints(env, s, cfg.rewards) == 0.0
    cfg.rewards.ref_joints = 2.0
    assert np.isclose(rewards.ref_joints(env, s, cfg.rewards), 2.0)
    s.q = s.q + 0.2
    assert rewards.ref_joints(env, s, cfg.rewards) < 1.0
