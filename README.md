# Juan learns to walk

Reinforcement learning for **Juan**, a 43 cm, 8-servo biped. The policy is trained in MuJoCo with PPO and runs on the real robot's Raspberry Pi, steered from a web dashboard.

> **Note:** this is a personal research project, developed in the open and changing often: the `dev` branch is work in progress, and results and policies are tested only on this one robot. Running a policy on other hardware is at your own risk. Issues and questions are welcome, but there is no support. Code under Apache 2.0, robot design and policies under CC BY-NC 4.0 (see [NOTICE](NOTICE)).

**Status (December 2026):** Juan walks on the real robot at 0.15–0.17 m/s with the walk policy, turns on command and survives moderate shoves; it falls when stopped dead from fast walking (the dashboard eases the speed down). The speed policy runs at 0.32 m/s on average on the robot (0.45 m/s at its fastest, Dec 11) but fell in 8 of 9 runs, 1–4 s after starting. No current policy walks backward or sideways. Getting up from lying face down works in the simulator but not yet on the robot (`juan_getup_20`, `juan_getup_23` in November, `juan_getup_42_settle` in 2 tries on Dec 11).

The robot offers one policy per role; the roles are named in [robot/policies/roles.json](robot/policies/roles.json) (set with `python scripts/policies.py <role> <name>`). The current roles (simulator numbers on the servo model fitted to the robot, see the table below):

| Role | Policy | In the simulator | On the robot |
|---|---|---|---|
| walk (preselected) | `juan_v7_49_straight` | 0.25 m/s at full forward command; turns at the commanded rate (±0.4 rad/s); falls on 2 of 8 robots with randomized physics at half strength | 0.15–0.17 m/s forward (Dec 9) |
| speed | `juan_v7_55_speed_fitted_at5M` | 0.40 m/s, no falls on the nominal robot; falls on 6 of 8 randomized robots; does not steer | 0.32 m/s average, 0.45 m/s peak; fell in 8 of 9 runs (Dec 11) |
| follow | `juan_v7_42_quick_best` | the walker the camera's Follow mode uses | |
| getup | `juan_getup_42_settle` | up 20/20 on nominal and on randomized robots; handed over to the walk policy as on the robot, standing at 10 s in 4/30 | never up in 2 tries (Dec 11) |

Next for the speed role, not yet tried on the robot: `juan_v7_58_speed_steer` (Dec 12; trained on randomized physics with 60–100 ms delay, then with steering). In the simulator: 0.39 m/s, steers at ±0.4 rad/s without falling, and falls on 2 of 8 randomized robots, as often as the walk policy.

The simulator numbers come from the run reports in `runs/logs/` (not in git). In git, `checkpoints/` holds the full training state of `juan_v7_12b_pushes_best` and `juan_v7_13_straight` (the straightest walk on hardware), to fine-tune from. How each fine-tune was made: [docs/training.md](docs/training.md#fine-tune-recipes).

| | |
|---|---|
| Size, weight | 43 cm tall, 1627 g weighed with batteries (the parts list: [docs/hardware.md](docs/hardware.md)) |
| Legs | 4 joints each: hip roll, hip pitch, knee, ankle |
| Servos | 8 × Hiwonder HTD-35H serial bus servos (datasheet: 3.4 Nm, 5.8 rad/s at 11.1 V; fitted to the robot's logs: 3.2 Nm, 4.3 rad/s, 70–90 ms from command to motion), all on one BusLinker USB board |
| Computer | Raspberry Pi 4, policy at 50 Hz |
| Sensors | LSM9DS1 IMU (accelerometer + gyro), servo angle readback, Pi camera |
| Power | 3S LiPo for the servos, a separate pack for the Pi |

---

## Quick start

```bash
# setup (uv: https://docs.astral.sh/uv/). Installs the exact versions in uv.lock, the ones every result here came from
uv sync
source .venv/bin/activate
pytest -q                                      # ~20 s: config, simulator, policy export, robot code, dashboard

# the robot's dashboard without a robot
python -m robot.dashboard --fake               # stand-in hardware (robot/fake.py): http://localhost:8000
python -m robot.dashboard --sim                # the dashboard driving Juan in MuJoCo (Mac only); --physics nominal|measured|randomized, --seed

# drive the trained policy with the arrow keys (macOS needs mjpython for the viewer)
mjpython scripts/play.py                       # boot sequence, then the policy; --robust / --pushes for harder physics

# how well does it walk?
python scripts/evaluate.py -n 3                # speed, gait, impacts, smoothness; video in out/eval/
python scripts/analysis/walk_test.py checkpoints/juan_v7_13_straight      # speed, falls, drift, weave, gait at 0.1-0.6 m/s

# fine-tune it, export it for the robot and judge it against the start: ~1.5 h on an 18-core Mac
./scripts/finetune.sh v7/juan_v7_37_my_run    # extra options go to train.py, e.g. --reward heading=3.0
tensorboard --logdir runs                      # charts while it trains (see docs/training.md)
# -> robot/policies/juan_v7_37_my_run.npz (checked step by step against the simulator), runs/logs/v7/juan_v7_37_my_run_report.txt
```

Without uv: `pip install -r requirements.txt` installs the project (editable) with the dependencies in `pyproject.toml`, at whatever versions pip picks rather than the ones in `uv.lock`; pytest is not included (`pip install pytest`).

`checkpoints/` holds the training state (network, normalization, curricula, config) of the two policies above, so you can fine-tune from them. Training outputs go to `runs/<generation>/<name>/` (not in git; layout, names and the run index: [docs/runs.md](docs/runs.md)). Every script, current or kept as a record: [scripts/README.md](scripts/README.md). Run everything from the project folder, and keep the project out of iCloud-synced folders: iCloud turns checkpoints into placeholders that hang training.

---

## How it works

```
Onshape CAD ─onshape-to-robot─▶ juan/robot.xml ─scripts/model/postprocess_onshape.py─▶ juan/rl_scene.xml
                                                                                            │
biped_rl/robots/juan.py ───▶ biped_rl/tasks/locomotion/ ◀───────────────────────────────────┘
(joints, servo numbers)      env.py       simulation loop, servo model
                             mdp/         commands, observations, rewards, terminations,
                                          events (randomization, pushes), curricula
                             env_cfg.py   every setting
                                   │
                                   ▼
            scripts/train.py + biped_rl/training/ (PPO, stages, TensorBoard)
                                   │
                                   ▼
          runs/<gen>/<name>/ ──▶ scripts/evaluate.py, play.py, analysis/
                            ──▶ scripts/export_policy.py ──▶ robot/policies/*.npz ──▶ robot/ (on the Pi)
```

The layout follows Berkeley Humanoid Lite [[1]](#references): a robot description, a task made of small term modules, a training package and thin scripts. The training recipe follows Li et al. [[2]](#references).

Two more tasks use the same robot, servo model and observations. **Getting up** ([biped_rl/tasks/getup.py](biped_rl/tasks/getup.py), `scripts/train_getup.py`, exported by `scripts/export_getup.py` to `robot/policies/getup/`): from lying face down to a lunge, where the walking policy takes over and squares the feet; what was tried and why it failed is in that file's docstrings and in [docs/experiments-2026-11.md](docs/experiments-2026-11.md). **The free run (v11)**: a walker trained from scratch for speed only, from straight legs, with no gait clock; it never learned to stand still ([docs/training.md](docs/training.md#the-free-run-v11-speed-from-scratch)).

See [docs/training.md](docs/training.md) for the servo model, observations, commands, reward terms, randomization, training stages, TensorBoard, the analysis tools, updating the model from Onshape and troubleshooting.

---

## The real robot

Everything in [robot/](robot/) runs on the Raspberry Pi and needs only `pyserial`, `smbus2` and `numpy`, not the training stack: `python3 -m robot.dashboard` serves a web page to calibrate, monitor and drive Juan. Details in [docs/robot.md](docs/robot.md); the parts in [docs/hardware.md](docs/hardware.md); setup and first power-on, step by step, in [docs/bringup.md](docs/bringup.md).

---

## Project layout

| Path | What |
|---|---|
| [biped_rl/robots/juan.py](biped_rl/robots/juan.py) | Juan: model path, feet, joint conventions, mirror pairs, home pose, servo numbers (estimated and measured) |
| [biped_rl/tasks/locomotion/](biped_rl/tasks/locomotion/) | The walking task: [env.py](biped_rl/tasks/locomotion/env.py) (simulation loop, servo model), [env_cfg.py](biped_rl/tasks/locomotion/env_cfg.py) (every setting), [mdp/](biped_rl/tasks/locomotion/mdp/) (commands, observations, rewards, terminations, events, curricula) |
| [biped_rl/tasks/getup.py](biped_rl/tasks/getup.py) | Getting up from lying face down (`GetUpEnv`, a `BipedEnv` with its own reward and start) |
| [biped_rl/training/](biped_rl/training/) | PPO hyperparameters, training stages, TensorBoard dashboard and clips, runtime guards |
| [biped_rl/policy.py](biped_rl/policy.py), [symmetry.py](biped_rl/symmetry.py), [motions.py](biped_rl/motions.py), [runs.py](biped_rl/runs.py) | Asymmetric mirror-symmetric actor-critic; mirror maps; the boot sequence; loading a trained run |
| [scripts/](scripts/) | Training, fine-tuning, export, evaluation, deployment; [analysis/](scripts/analysis/) (tests of policies, robot logs); [model/](scripts/model/) (CAD export → RL model, the 3D view's model). Index: [scripts/README.md](scripts/README.md) |
| [checkpoints/](checkpoints/) | Training state of v7_12b and v7_13, to fine-tune from |
| [robot/](robot/) | Runs on the Pi, numpy only: hardware and safety, the dashboard ([web/](robot/web/)), the policy loop; [fake.py](robot/fake.py) and [sim.py](robot/sim.py) stand in for the hardware |
| [robot/policies/](robot/policies/) | Exported policies (`*.npz`; `getup/` for getup); [roles.json](robot/policies/roles.json) names the one per role that the dashboard offers and `deploy_pi.sh` copies |
| [juan/](juan/) | The model: Onshape export (`robot.xml`, `scene.xml`, meshes in `assets/`) and the RL-ready `rl_robot.xml` / `rl_scene.xml` |
| [tests/](tests/) | `pytest`: run before every commit (CI runs ruff and pytest on every push) |
| [docs/](docs/) | [training.md](docs/training.md), [robot.md](docs/robot.md), [hardware.md](docs/hardware.md), [bringup.md](docs/bringup.md), [runs.md](docs/runs.md), [camera-stabilization.md](docs/camera-stabilization.md), [experiments-2026-11.md](docs/experiments-2026-11.md) |
| [AGENTS.md](AGENTS.md) | For AI agents and contributors: the project's rules, conventions and where things stand |

---

## License

- **Code** (everything except the two items below): [Apache License 2.0](LICENSE). Use it in your own projects, commercial or not; keep the [NOTICE](NOTICE) file with any copy you distribute, so the credit stays.
- **Robot design** (`juan/`: the model and meshes) and **trained policies** (`checkpoints/`, `robot/policies/`): [CC BY-NC 4.0](LICENSES/CC-BY-NC-4.0.txt). Use and adapt them for non-commercial purposes with credit; ask for commercial use.

Everything is provided as is, without warranty and without support. If you use this work, please cite it ([CITATION.cff](CITATION.cff), or "Cite this repository" on GitHub).

---

## References

1. Y. Chi, Q. Liao, J. Long, X. Huang, S. Shao, B. Nikolic, Z. Li and K. Sreenath, "Demonstrating Berkeley Humanoid Lite: An Open-source, Accessible, and Customizable 3D-printed Humanoid Robot," arXiv:2504.17249, 2025. [Paper](https://arxiv.org/abs/2504.17249) · [Code](https://github.com/HybridRobotics/Berkeley-Humanoid-Lite). The code structure and the varied starting states.
2. Z. Li, X. B. Peng, P. Abbeel, S. Levine, G. Berseth and K. Sreenath, "Reinforcement learning for versatile, dynamic, and robust bipedal locomotion control," *The International Journal of Robotics Research*, vol. 44, no. 5, pp. 840–888, 2025. [arXiv:2401.16889](https://arxiv.org/abs/2401.16889). The staged training and the variety of commands as a source of robustness.
