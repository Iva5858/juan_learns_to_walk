"""StallStop (train.py --stop-after-stall) and the physics curriculum's difficulty_ignores_breaks."""
from types import SimpleNamespace

from biped_rl.tasks.locomotion import EnvConfig
from biped_rl.tasks.locomotion.mdp import curriculums
from biped_rl.training.callbacks import StallStop


class FakeVec:
    def __init__(self):
        self.level = 0.0

    def env_method(self, name):
        return [{"difficulty": self.level, "speed_max": 0.4}] * 3


def test_stall_stop_ends_training_after_patience_steps_without_a_new_high():
    cb = StallStop(patience=1000, min_gain=0.01)
    vec = FakeVec()
    cb.init_callback(SimpleNamespace(get_env=lambda: vec, logger=SimpleNamespace(record=lambda *a: None)))
    for steps, level in ((0, 0.1), (500, 0.3), (1200, 0.305), (1400, 0.2)):   # 0.305: not a gain of 0.01
        cb.num_timesteps, vec.level = steps, level
        cb._on_rollout_end()
        assert cb._on_step()
    cb.num_timesteps = 1500
    cb._on_rollout_end()
    assert not cb._on_step()                          # 1000 steps since the high at 500


def test_difficulty_can_ignore_hardware_limit_stops():
    cfg = EnvConfig()
    env = SimpleNamespace(cfg=cfg)
    assert not curriculums.counts_as_up(env, fell=False, broke=True)         # default: a stop is a failure
    cfg.randomization.difficulty_ignores_breaks = True
    assert curriculums.counts_as_up(env, fell=False, broke=True)
    assert not curriculums.counts_as_up(env, fell=True, broke=True)          # a fall is one either way
