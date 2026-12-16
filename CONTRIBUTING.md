# Contributing

Juan is a personal project, shared so others can build on it. Questions, build reports, bug reports and pull
requests are welcome; answers may take a while.

## Asking and reporting

- **Building your own:** open an issue with the "Build question" template. Photos help.
- **A bug:** the "Bug report" template. Say what you ran, on what (Mac, Linux, Pi), and paste the error.
- **Your own robot walking:** please share it in an issue or discussion, with a video if you have one.

## Setting up

```bash
uv sync && source .venv/bin/activate   # Python 3.11, the exact versions in uv.lock
pytest -q                              # about 20 s; all must pass
ruff check .                           # line length 150
pre-commit install                     # optional: ruff and file checks on every commit
```

`python -m robot.dashboard --fake` runs the robot's dashboard on stand-in hardware, and `--sim` runs it on Juan in
MuJoCo (Mac only), so the robot code can be tried without a robot.

## Pull requests

- One change per pull request, with a line in [CHANGELOG.md](CHANGELOG.md) under "Unreleased".
- CI runs ruff and pytest on every push; both must pass. Keep new tests fast (mark slow ones `@pytest.mark.slow`).
- **New reward terms and settings are off by default** (weight 0, flag 0), so old runs and their configs keep
  behaving as before. To remove a setting, add it to `env_cfg.REMOVED` with its off value.
- **Code in `robot/` stays numpy-only** (it runs on the Pi without the training stack) and keeps the safety rules:
  temperature locks, joint-limit clamping, the tilt stop and the link timeouts.
- **Don't bypass the export checks.** `export_policy.py` checks that the numpy network matches PyTorch and that the
  robot's controller reproduces the simulator's observations step by step; if they fail, the robot would see
  different inputs than in training.
- **Judge a policy by tests, not training reward:** `scripts/analysis/walk_test.py`, `stand_pushes.py`,
  `getup_handover.py`, on the measured servos and on randomized physics, and watch the videos. Include their output
  in the pull request.
- Never commit `robot/calibration.json` (each robot has its own), `.env`, training runs or videos.

More on the code's conventions: [AGENTS.md](AGENTS.md). Training: [docs/training.md](docs/training.md).

## Licenses

Code contributions are under the [Apache License 2.0](LICENSE). Contributions to the robot design (`hardware/`,
`juan/`, `biped_v7_mujoco/`) and trained policies are under [CC BY-NC 4.0](LICENSES/CC-BY-NC-4.0.txt), as the rest of
them. See [NOTICE](NOTICE).
