**What this changes and why:**

**How it was tested** (pytest, ruff, and for a policy or training change: walk_test / stand_pushes / getup_handover
output on the measured servos and randomized physics):

- [ ] `pytest -q` and `ruff check .` pass
- [ ] New settings and reward terms are off by default
- [ ] `robot/` stays numpy-only and keeps its safety rules
- [ ] A line in CHANGELOG.md under "Unreleased"
- [ ] No `robot/calibration.json`, `.env`, runs or videos
