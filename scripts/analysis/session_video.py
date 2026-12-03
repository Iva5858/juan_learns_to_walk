"""What to expect on the robot: film runs driven like the dashboard (stand, start, speed up to 0.6 m/s, stop, start
again: biped_rl/training/callbacks.py SESSION_SCRIPT) side by side on the nominal robot, a randomized one at half
strength, one as the run trained (its saved curricula) and one at full strength with shoves,
captioned with the command, the distance walked and any fall. The same clip train.py --video session films.

Each run is filmed on its own robot model and randomization, or on another run's with --robot-from (e.g. a joint-play
run's, to see an older policy on the robot with play). Measured servos, as the analysis scripts.

    python scripts/analysis/session_video.py runs/v7/juan_v7_25_stand runs/test/juan_play_test2 \
        --robot-from runs/test/juan_play_test2          # -> out/session/<run>.mp4
"""
import argparse
import sys
from pathlib import Path

import imageio

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from biped_rl.runs import load_policy  # noqa: E402
from biped_rl.tasks.locomotion import EnvConfig  # noqa: E402
from biped_rl.training.callbacks import end_of_clip, film_session, session_envs  # noqa: E402


def film(run, robot_from=None, out_dir=Path("out/session")):
    cfg = EnvConfig.load(run)
    if robot_from:
        other = EnvConfig.load(robot_from)
        cfg.robot, cfg.randomization = other.robot, other.randomization
    cfg.use_measured_servos()
    model, norm = load_policy(run, cfg)
    envs = session_envs(cfg)
    training = (1.0, cfg.randomization.push_velocity)        # the "as in training" panel: its saved curricula
    saved = Path(run) / "curriculum.json"
    if saved.exists():
        import json
        st = json.loads(saved.read_text())
        rc = cfg.randomization
        training = (float(st.get("difficulty") or 1.0) if rc.physics_curriculum else 1.0,
                    min(float(sum(st["push_level"]) / len(st["push_level"])), rc.push_velocity) if rc.push_curriculum
                    else rc.push_velocity)
    frames, results = film_session(lambda o: model.predict(norm.normalize_obs(o), deterministic=True)[0], envs,
                                   delay=cfg.randomization.action_delay_steps[0], training=training)
    fps = round(1 / envs[0][2].dt) // 4
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{Path(run).name}{'_on_' + Path(robot_from).name if robot_from else ''}.mp4"
    imageio.mimsave(path, end_of_clip(frames, fps), fps=fps)
    for label, ended, dist, why in results:
        print(f"  {Path(run).name:<26} {label:<20} walked {dist:+.2f} m  " + (f"{why} at {ended:.1f} s" if ended else "stayed up"))
    print(f"  -> {path}")
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+")
    p.add_argument("--robot-from", help="film on this run's robot model and randomization instead of each run's own")
    p.add_argument("--out", default="out/session")
    a = p.parse_args()
    for run in a.runs:
        film(run, a.robot_from, Path(a.out))
