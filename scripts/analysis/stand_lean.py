"""Standing lean: how far a walking policy holds the torso off upright when commanded to stand still (and walking
slowly), on the nominal robot of its own config, with and without a fixed torso centre-of-mass shift
(RandomizationConfig.com_bias: one robot's off-centre weight). On Juan the logs showed -3 deg roll (right side down)
standing, matched in sim by the torso's weight 2 cm right of centre (y = -0.02); a policy that corrects it holds
the roll near 0 with the shift.

    python scripts/analysis/stand_lean.py runs/v7/juan_v7_48_video02 runs/v7/<new>
    python scripts/analysis/stand_lean.py runs/v7/<a> --com-bias 0,-0.02,0 --json out/lean.json

Per run: median roll and pitch [deg] (- roll = right side down, + pitch = leaning forward) over seconds 2-10, standing
and at 0.2 m/s forward, with the shift and without; the median over SEEDS starts, and how many of them fell.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from biped_rl.runs import load_policy
from biped_rl.tasks.locomotion import BipedEnv, EnvConfig

SECONDS, SKIP_S = 10.0, 2.0
SEEDS = (1, 2, 3)


def lean_once(run, bias, vx, seed):
    """(median roll, median pitch) in degrees, or None if it fell."""
    cfg = EnvConfig.load(run)
    r = cfg.randomization
    r.enabled, r.physics_curriculum, r.push_curriculum, r.push_velocity = False, False, False, 0.0
    model, norm = load_policy(run, cfg)
    env = BipedEnv(cfg.to_dict())
    env.reset(seed=seed)
    env.model.body_ipos[env.robot.root] += np.asarray(bias, dtype=float)
    env.settle_at_home()
    obs = env.start_policy()
    env.episode.next_push = 1e9
    env.set_command(vx, 0.0, 0.0)
    rolls, pitches = [], []
    for i in range(int(SECONDS / env.dt)):
        obs, _, term, _, _ = env.step(model.predict(norm.normalize_obs(obs), deterministic=True)[0])
        if term:
            return None
        if i * env.dt >= SKIP_S:
            g = env.gravity_body()
            rolls.append(np.degrees(np.arctan2(g[1], -g[2])))
            pitches.append(np.degrees(np.arctan2(g[0], -g[2])))
    env.close()
    return float(np.median(rolls)), float(np.median(pitches))


def lean(run, bias, vx):
    """{roll, pitch: medians over the starts that stayed up (None if all fell), fell: how many fell}."""
    res = [lean_once(run, bias, vx, s) for s in SEEDS]
    up = [r for r in res if r is not None]
    return {"roll": float(np.median([r[0] for r in up])) if up else None,
            "pitch": float(np.median([r[1] for r in up])) if up else None, "fell": len(res) - len(up)}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("runs", nargs="+")
    p.add_argument("--com-bias", default="0,-0.02,0", help="torso centre-of-mass shift x,y,z [m] (default: Juan's, 2 cm right)")
    p.add_argument("--json", help="save the numbers here")
    a = p.parse_args()
    bias = [float(v) for v in a.com_bias.split(",")]
    out = {}
    fmt = lambda r: (f"all {r['fell']} FELL" if r["roll"] is None else
                     f"roll {r['roll']:+5.1f} pitch {r['pitch']:+5.1f}" + (f" ({r['fell']} fell)" if r["fell"] else ""))
    print(f"{'policy':32s} | with the shift {a.com_bias}: standing / 0.2 m/s | without: standing / 0.2 m/s")
    for run in a.runs:
        res = {f"{label}_{name}": lean(run, b, vx) for label, b in (("shift", bias), ("none", [0, 0, 0]))
               for name, vx in (("stand", 0.0), ("walk", 0.2))}
        out[run] = res
        print(f"{Path(run).name:32s} | {fmt(res['shift_stand'])} / {fmt(res['shift_walk'])} | "
              f"{fmt(res['none_stand'])} / {fmt(res['none_walk'])}", flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
