# scripts/

Every file here, one line each, from its own docstring or header (most of the Python ones list their options with `--help`).
Run them from the project folder, with the environment active (`source .venv/bin/activate`).

## Command-line conventions

Three styles, kept as they are because run records and docs use them:
- **Training** names the new run: `scripts/train.py --run-name <generation>/<name>` (also `train_getup.py`; the
  shell scripts take the same `<generation>/<name>` as their first argument). A bare name is refused ([docs/runs.md](../docs/runs.md)).
- **Analysis and export** take run paths as positional arguments: `scripts/analysis/walk_test.py runs/v7/<a> runs/v7/<b>`,
  `scripts/export_policy.py runs/v7/<a>`.
- **evaluate.py and play.py** take one run with `--run runs/v7/<a>` (default `checkpoints/juan_v7_12b_pushes_best`).

## Current tools

| File | What it does |
|---|---|
| [train.py](train.py) | Train a walking policy with PPO (Stable-Baselines3); every setting in `env_cfg.py` and `ppo.py`; output in `runs/<generation>/<name>/` |
| [train_getup.py](train_getup.py) | Train a policy to get up from lying face down (`biped_rl/tasks/getup.py`), from scratch or resumed |
| [finetune.sh](finetune.sh) | Fine-tune a walking policy, export final and best for the robot, and judge them against the start (walk test with KEEP / NOT BETTER, moves, shoves); report in `runs/logs/` |
| [speed_chain.sh](speed_chain.sh) | The free run (v11), chained: stage `speed` from scratch, a gate, then `speed_physics` on randomized robots and on the measured servos; tests and exports every stage |
| [export_policy.py](export_policy.py) | Export a trained walking policy to `robot/policies/<name>.npz` (numpy only), after checking it against PyTorch and the simulator step by step |
| [export_getup.py](export_getup.py) | The same for a getup policy, to `robot/policies/getup/` |
| [evaluate.py](evaluate.py) | Evaluate a policy: gait quality, smoothness, robustness (`--robust`), speed per command (`--sweep`), video in `out/eval/` |
| [play.py](play.py) | Drive a policy with the keyboard in the MuJoCo viewer (macOS: `mjpython`), after the robot's boot sequence; `--test` without a window |
| [policies.py](policies.py) | Which exported policy plays which role on the robot (`robot/policies/roles.json`): walk, speed, getup |
| [deploy_pi.sh](deploy_pi.sh) | Bring the Pi up to date: the code (git pull of the same branch), the models, and the role policies (rsync); keeps the Pi's calibration; needs `PI=<user>@<your-pi>.local` (your own Pi) |
| [getup_pool.py](getup_pool.py) | Save the states where a getup policy hands over to the walker, for the walker to practise taking over (`--randomization start_pool=...`) |
| [rescale_actions.py](rescale_actions.py) | Give a trained policy a larger or smaller action range without changing what it does |
| [runs_index.py](runs_index.py) | Write `runs/INDEX.md` (every run, by generation); `--note` sets a run's one-line note |
| [check_robot_joints.py](check_robot_joints.py) | Check that the robot's joint table (`robot/joints.py`) matches the simulator |
| [check_gestures.py](check_gestures.py) | Check every gesture (`robot/gestures.py`) on the simulated Juan before it runs on the robot |
| [record_camera.sh](record_camera.sh) | Record the robot's camera, raw and IMU-stabilized, then a side-by-side video in `out/camera/`; needs `HOST=<your-pi>.local` |
| [repair_pi_git.py](repair_pi_git.py) | Restore corrupt loose Git objects on the Pi from this computer's copies (changes only `.git`); needs `PI=<user>@<your-pi>.local` |

### model/

| File | What it does |
|---|---|
| [model/postprocess_onshape.py](model/postprocess_onshape.py) | Turn the onshape-to-robot export into `juan/rl_robot.xml` and `juan/rl_scene.xml`: BoM masses, joint conventions, ranges, soles, collision boxes, IMU site, home pose |
| [model/sync_joint_limits.py](model/sync_joint_limits.py) | Give the simulator the joint ranges measured on the robot (from a calibration file); `--write` writes them |
| [model/web_model.py](model/web_model.py) | Juan's model for the dashboard's 3D view (`robot/web/model/`); run again after `juan/` changes |

### analysis/

| File | What it does |
|---|---|
| [analysis/walk_test.py](analysis/walk_test.py) | Walking the way the real robot does it (stand, take over, 8 s straight) at 0.1–0.6 m/s on randomized robots, calm and shoved; `--verdict`, `--moves` |
| [analysis/stand_pushes.py](analysis/stand_pushes.py) | Standing shove test: one shove from each of 8 directions at growing strength |
| [analysis/free_run_test.py](analysis/free_run_test.py) | Free-run (v11) policies: net speed, falls, cadence, lift, landings, torque, knee direction, on four robots |
| [analysis/getup_handover.py](analysis/getup_handover.py) | Getting up, then the walking policy takes over: does the robot end up standing? |
| [analysis/getup_balance.py](analysis/getup_balance.py) | Getting up and staying up on the getup policy alone, as the robot's "Get up" without a walker runs it |
| [analysis/standing.py](analysis/standing.py) | An exported policy through the robot's own controller: standing lean, offset from home, the jump at take-over, straight walking |
| [analysis/replay.py](analysis/replay.py) | Replay a robot log through the simulator, window by window; over a grid of servo models it finds the one that matches |
| [analysis/replay_video.py](analysis/replay_video.py) | A robot log rendered in 3D with its telemetry (no physics) |
| [analysis/robot_runs.py](analysis/robot_runs.py) | What the real robot did in its logged runs: speed, drift, turning, weave, lift, lean per stretch of constant command |
| [analysis/policy_video.py](analysis/policy_video.py) | Film a policy following a fixed sequence of commands in one episode, side view |
| [analysis/one_foot.py](analysis/one_foot.py) | Static check: is there a pose in which Juan can stand on one foot within 80% of stall torque? |

### handcrafted/

| File | What it does |
|---|---|
| [handcrafted/build_walker.py](handcrafted/build_walker.py) | A walking policy whose every weight is set by hand (no training), in the robot's policy format, to `out/handcrafted/` |
| [handcrafted/test_walker.py](handcrafted/test_walker.py) | Test the hand-built walker in the simulator the way walk_test tests trained policies |

## Records of past sessions (not maintained)

Dated one-night chains and ladders. They are kept as the record of how those runs were made: the reports and logs in
`runs/logs/` name them, and each run's `run.json` holds the `train.py` command line the chain issued. They are not
kept up to date with the code: read them, don't rerun them as they are.

| File | What it was |
|---|---|
| [overnight_walk.sh](overnight_walk.sh) | 2026-11-07 plan: getup servo care, then the walker's moves, servo care and consolidation, each gated by tests |
| [overnight_gate.py](overnight_gate.py) | The gates of overnight_walk.sh: does a stage pass, and which run to continue from |
| [overnight_balance.sh](overnight_balance.sh) | 2026-11-08 plan: a getup that stands balanced on its own; two bases, then one change per arm |
| [overnight_balance_b.sh](overnight_balance_b.sh) | A copy of overnight_balance.sh (that one was running), picked up after stopping its from-scratch run early |
| [overnight_speed.sh](overnight_speed.sh) | 2026-11-10 plan: speed policy and default walker on the servo model fitted on Nov 8 |
| [overnight_speed2.sh](overnight_speed2.sh) | 2026-11-12 plan: the free-run line only (made `juan_v11r_pay15`) |
| [overnight_v11.sh](overnight_v11.sh) | One night of free-run training: kp ladder, physics, pushes, steering, servo protection |
| [ladder.sh](ladder.sh) | One setting raised step by step on the free run, stopping at the first rung that fails its gate |
| [delay_ladder.sh](delay_ladder.sh) | The same for the servo delay (`nominal_delay_range`) |
| [getup_ladder.sh](getup_ladder.sh) | Getting up on the corrected model (2026-11-07), the servo delay widened one step per rung, then randomized robots |
