"""Juan v7 (biped_v7_mujoco/mjcf/rl_scene.xml, scripts/model/build_v7.py) keeps the current model's conventions:
the same joints, axes, limits and servos, and a body frame in the same place, so policies and tools carry over."""
import mujoco
import numpy as np
import pytest

from biped_rl.robots import PROJECT
from biped_rl.symmetry import check_robot_mirror
from biped_rl.tasks.locomotion import BipedEnv, EnvConfig

V7 = "biped_v7_mujoco/mjcf/rl_scene.xml"


def home(path):
    m = mujoco.MjModel.from_xml_path(str(PROJECT / path))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    mujoco.mj_forward(m, d)
    return m, d


def test_v7_joints_match_the_current_model():
    (m0, d0), (m1, d1) = home("juan/rl_scene.xml"), home(V7)
    names = [m0.joint(j).name for j in range(1, m0.njnt)]
    assert names == [m1.joint(j).name for j in range(1, m1.njnt)]
    for n in names:
        j0, j1 = m0.joint(n).id, m1.joint(n).id
        assert m0.body(m0.jnt_bodyid[j0]).name == m1.body(m1.jnt_bodyid[j1]).name
        np.testing.assert_allclose(d1.xaxis[j1], d0.xaxis[j0], atol=1e-6)   # +y pitch on both legs
        across = [1, 2] if "roll" in n else [0, 2]                           # the anchor across the axis
        np.testing.assert_allclose(d1.xanchor[j1][across] - d1.xpos[1][across],
                                   d0.xanchor[j0][across] - d0.xpos[1][across], atol=0.001)
        np.testing.assert_allclose(m1.jnt_range[j1], m0.jnt_range[j0])
        for f in ("dof_damping", "dof_armature", "dof_frictionloss"):
            assert getattr(m1, f)[m1.jnt_dofadr[j1]] == pytest.approx(getattr(m0, f)[m0.jnt_dofadr[j0]])
    np.testing.assert_allclose(m1.actuator_gainprm[:, 0], m0.actuator_gainprm[:, 0])
    np.testing.assert_allclose(m1.actuator_forcerange, m0.actuator_forcerange)
    np.testing.assert_allclose(m1.site("imu").pos, m0.site("imu").pos, atol=0.003)   # same body frame
    assert m1.body_subtreemass[1] == pytest.approx(1.6942, abs=0.001)          # measured_weights.json


def test_v7_stands_in_the_training_env():
    cfg = EnvConfig()
    cfg.use_measured_servos()
    cfg.robot.model_path = V7
    env = BipedEnv(cfg.to_dict())
    env.reset(seed=0)
    assert check_robot_mirror(env) < 0.001
    assert np.abs(env.soles()[0][:, 2]).max() < 0.002          # home: soles on the floor
    env.settle_at_home()
    for _ in range(50):                                         # 1 s holding home
        *_, terminated, truncated, _ = env.step(np.zeros(8, np.float32))
        assert not terminated
    assert env.gravity_body()[2] < -0.99
