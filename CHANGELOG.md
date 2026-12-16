# Changelog

Milestones of the project, newest first. The full story of what was tried and why it failed:
[docs/video_notes.md](docs/video_notes.md) and [docs/experiments-2026-11.md](docs/experiments-2026-11.md).

## Unreleased

## 1.0.0: December 2026

The first release meant for building your own.

- **Hardware:** [hardware/](hardware/) with the parts list and prices ([bom.csv](hardware/bom.csv), $614 in parts),
  the printed parts ([printed_parts.csv](hardware/printed_parts.csv), [stl/](hardware/stl/)), assembly and wiring.
- **Speed:** policies trained on the servo model fitted to the robot (4.3 rad/s, 3.2 N·m, braking, 60–80 ms delay)
  from Dec 10. On the robot the speed policy `juan_v7_55_speed_fitted_at5M` ran 0.32 m/s on average and 0.45 m/s
  over its fastest second, but fell in 8 of 9 runs. `juan_v7_58_speed_steer` (randomized physics, 60–100 ms delay,
  steering) is not yet tried on the robot.
- **Learning from zero:** the first from-scratch walkers (v13). Standing still had been the reward's easiest
  answer; a penalty for standing on a walk command, a bonus near the commanded speed and penalties faded in from 1 %
  of their weight fixed it.
- **Robot:** the STAND pose (the walker's own crouch) for Home, boot and shutdown; the walker starts from it. Servo
  temperature limit 75 °C (the servo's own cutoff is about 85 °C). `robot/servo_test.py` measures a servo's noise,
  step response, dead band and lag. Restored the deep bird gestures and added choreographed dance routines that
  follow a tempo.
- **Camera:** following a person (`robot/follow.py`, at about 1 m), reacting to faces and expressions, a developer
  console at `/dev` with the detections.
- **Getting up:** `juan_getup_42_settle` straightens the legs first; up 20/20 in the simulator, not yet on the robot.

## 0.9: November 2026

- The robot re-weighed (1627 g) and the legs modelled as boxes; a bug that capped the servo delay at 40 ms fixed.
- Getting up from lying face down (`biped_rl/tasks/getup.py`), handed over to the walk policy.
- The current design's model (`biped_v7_mujoco/`) with the generative-design legs, and a joint-play model.
- The new dashboard (Drive, Actions, Status, Setup), the MuJoCo-backed `--sim` mode, voice and gestures.
- The free run (v11): a walker trained from scratch for speed alone.

## 0.8.0: October 25, 2026

- **First steps on the robot (Oct 23),** `juan_v7_8_best`, on the first try.
- The servo model fitted to the robot's own walking logs (about 5× stiffer than the bench tests, 70–90 ms from
  command to motion) and a 4 Hz gyro filter: 0.20 m/s on the robot (Oct 25).
- Symmetry by construction: the network averages its action with the mirrored action for the mirrored situation.
- Training on randomized physics, servo delay, gear slack, sensor bias and shoves; export to numpy checked step by
  step against the simulator.
- Open-source release: Apache-2.0 code, CC BY-NC 4.0 design and policies, CI, tests.

## October 6–7, 2026

First training runs; first walk in the simulator (`walk_v3`, Oct 7).
