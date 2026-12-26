"""The session clip (train.py --video session, scripts/analysis/session_video.py): driven like the dashboard on the
nominal robot and randomized ones, captioned."""
import mujoco
import numpy as np
import pytest

from biped_rl.tasks.locomotion import EnvConfig
from biped_rl.training import callbacks


def can_render():
    """An OpenGL context: missing on some CI machines (GitHub's macos-15 runners: CGLError invalid pixel format)."""
    try:
        mujoco.Renderer(mujoco.MjModel.from_xml_string("<mujoco/>"), 8, 8).close()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not can_render(), reason="no OpenGL context on this machine")
def test_session_films_every_robot_with_captions_and_reports_endings(monkeypatch):
    monkeypatch.setattr(callbacks, "SESSION_SCRIPT", ((0.0, 0.0), (0.2, 0.3), (0.6, None)))
    cfg = EnvConfig()
    cfg.randomization.push_velocity = 0.25
    envs = callbacks.session_envs(cfg, size=(60, 80))
    assert len(envs) == 4 and not envs[0][2].cfg.randomization.enabled and envs[1][2].cfg.randomization.enabled
    frames, results = callbacks.film_session(lambda o: np.zeros(8), envs, every=5, training=(0.7, 0.2))
    assert len(frames) == 6 and frames[0].shape == (60, 320, 3)           # 30 steps, one frame in 5, 4 panels
    assert frames[0][:30].mean() < frames[0][30:].mean()                   # the black caption bar on top
    labels = [r[0] for r in results]
    assert labels[0] == "nominal robot" and labels[1].startswith("randomized #") and labels[1].endswith(": strength 0.50")
    assert labels[2].startswith("as in training #") and labels[2].endswith(": strength 0.70, shoves 0.20")
    assert labels[3].startswith("hardest #") and labels[3].endswith(": strength 1.00, shoves 0.25")   # the run's own cap
    assert envs[2][2].curriculum.difficulty == 0.7 and envs[2][2].cfg.randomization.push_velocity == 0.2
    assert envs[0][2].cfg.randomization.push_velocity == 0.0                # no shoves on the nominal robot
    for _, ended, dist, why in results:
        assert ended is None or why in ("FELL", "HARDWARE LIMIT")
        assert abs(dist) < 0.5
    assert envs[0][2].command.vec[0] > 0.0                                  # the ramp reached a walking command
