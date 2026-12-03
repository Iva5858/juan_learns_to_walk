# Juan v7: the MuJoCo model from the new CAD

The next model of Juan. It is being tested next to the current one, `juan/rl_scene.xml`, which stays the default
until a policy trained here walks at least as well. Everything below the line "Biped v7 – MuJoCo model" describes
the CAD export as it arrived (`mjcf/biped_v7.xml`, `mjcf/scene.xml`), which is never edited.

## For training: `mjcf/rl_scene.xml`

`python scripts/model/build_v7.py` (from the project folder) turns the export into `mjcf/rl_robot.xml` +
`mjcf/rl_scene.xml`, with the project's conventions, so every script, test and policy can use it:

| | Export (`biped_v7.xml`) | For training (`rl_robot.xml`) |
|---|---|---|
| Names | `torso`, `left_hip` ... `left_foot` | `body`, `left_hip_link` ... `left_foot_link` (the code's and the dashboard's names) |
| Right leg pitch, knee, ankle axes | -y | +y: the training convention (positive = the leg or shin swings back, on both legs) |
| Joint limits | ±120° placeholder | the current model's: hip roll -26/+19° (mirrored on the right), hip pitch -112/+104°, knee -106/+110°, ankle -78/+79° |
| Joint damping / armature / friction loss | 0.10 / 0.01 / 0.05 placeholders | the current model's: 0.02 / 0.001 / 0.02 |
| Servos | kp 10, ±3.4 N·m placeholders | the current model's: kp 15, ±3.43 N·m. (Training replaces them with the fitted servo model anyway: `EnvConfig.use_measured_servos()`, 4.3 rad/s, 3.2 N·m, 70-90 ms delay) |
| Body frame | at the hip roll axis | on the floor under the hips, as in the current model (the IMU lands within 2 mm of the current model's; robot/sim.py's head camera keeps its place) |
| Mass | 1825.6 g (estimates, every part) | **1627 g**: every body scaled by the same factor (0.891) to the whole robot's weight on a scale (2026-11-07) |
| Inertia | full tensors | the same, as principal moments and axes (what the training's fast loader needs) |
| Keyframe | `stand`: legs straight | `home`: the crouch (hip pitch -0.4, knee 0.8, ankle -0.4 rad), soles just touching the floor |

Unchanged from the export: the shapes, the 289 collision pieces and their contact settings, the IMU site, the
sensors. The joints themselves were already the same as the current model's: across each axis, within 0.2 mm
(the anchors differ only along the axes, which doesn't change a hinge).

`mjcf/rl_scene_fine.xml` is the export README's setting for harder impacts: timestep 1 ms, robot contact
`solref 0.002 1` (soles `0.004 1`). About half the sinking, and half the speed.

### Use it
```bash
python scripts/model/build_v7.py                       # after any change to mjcf/biped_v7.xml
FROM=runs/v7/juan_v7_31_takeover36 STEPS=30000000 ./scripts/finetune.sh v7/juan_v7_37_newmodel \
    --robot model_path=biped_v7_mujoco/mjcf/rl_scene.xml
pytest -q tests/test_model_v7.py                       # joints, limits, servos, frame, mass, standing
```
finetune.sh's verdict then compares the new run on this model with FROM on the current model: the real question
(does the robot walk at least as well), not a same-model comparison.

### Your measured weights
1. Weigh the parts; fill "Measured each (g)" in the BOM sheet (blank = the estimate); download it as CSV.
2. `python scripts/model/build_v7.py --bom BOM.csv`: each body gets its own total from the sheet's
   "Total used (g)" (its mass and inertia scaled, centre of mass kept), instead of the uniform scaling to 1627 g.
   `--total-mass 0` keeps the export's estimates (1825.6 g).
(This replaces `apply_masses.py`, which did the same on the export.)

### Checked (2026-11-16)
| | Current model | v7 | v7 fine (1 ms) |
|---|---|---|---|
| Mirror check (biped_rl.symmetry) | 1.1 mm | 0.0 mm | 0.0 mm |
| Holds home 3 s, measured servos | yes | yes | yes |
| Soles sinking, standing | 0.35 mm | 0.02 mm | 0.01 mm |
| Centre of mass at home | 221.6 mm | 230.4 mm | 230.4 mm |
| Training env, steps per second (one core) | 2337 | 1413 | 909 |
| Raw MuJoCo steps per second | 77 k | 26 k | |

The current walker, `juan_v7_31_takeover36` (trained on the current model), on 12 randomized robots per speed:

| Command (m/s) | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | falls, calm | falls, shoved |
|---|---|---|---|---|---|---|---|---|
| Current model | 0.045 | 0.132 | 0.185 | 0.214 | 0.236 | 0.247 | 1/72 | 11/72 |
| v7 | 0.046 | 0.135 | 0.185 | 0.205 | 0.211 | 0.230 | 29/72 | 43/72 |

Same speeds; it falls at 0.4 m/s and up on the new body (centre of mass 9 mm higher, stiffer contact, different
soles). A fine-tune on this model comes before it can replace the current one.

### Notes
- Contact differs from the current model on purpose: robot pieces have priority over the floor (their friction
  wins): soles 1.0 (the current model's soles end up at 1.0 too), the rest of the robot 0.5 (the current model:
  1.0). This matters for falls and getting up. Training's friction randomization still scales every geom.
- The training env finds each foot's lowest point from all 32 collision pieces at once
  (`BipedEnv._foot_vertices`); without that the model trained at 842 steps/s.
- `scripts/` (CAD tools that built the export) and `apply_masses.py` are kept as they came and are not used by the
  project (and not linted: pyproject.toml).
- The dashboard's 3D view and `--sim` still use the current model.

---

# Biped v7 – MuJoCo model

Open it: `pip install mujoco` then `python -m mujoco.viewer --mjcf=mjcf/scene.xml`
(in the viewer's Rendering panel, geom group 2 = what you see, group 3 = the collision pieces).

## What is in the model
- **9 bodies**: torso (free-floating), then hip → thigh → shin → foot on each side.
- **8 hinge joints** at the servo axes: `left/right_hip_roll`, `_hip_pitch`, `_knee`, `_ankle`.
  - Zero = the CAD pose: legs straight, feet flat.
  - The right side's pitch, knee and ankle axes point along −y, so the same angle bends both legs the same way.
  - The range is ±120° for now. Put the real limits in once you have measured them.
- **8 position actuators**, one per joint, with the same names as the joints.
  - `kp = 10` and torque limited to ±3.4 N·m (the HTD-35H's 35 kg·cm).
- **Sensors**:
  - IMU at the LSM9DS1's place (site `imu`): `imu_quat`, `imu_gyro`, `imu_accel`;
  - joint positions.
- **Sites** `left_foot_sole` / `right_foot_sole` under the feet.
- **Keyframe** `stand`: standing on the floor, all joints at zero.

## Mass
- **Total 1825.6 g.** Every part is counted:
  - printed parts at their sliced weight;
  - servos at 64 g;
  - batteries, Pi, boards, horns, screws, inserts, cables and connectors, each at its real place in the CAD.
- **Inertia** comes from the parts' shapes (printed parts as uniform solids).
- **What has a shape:** only the printed parts and servos. Everything else is mass only, so it costs nothing to simulate.
- **Your own weights:** after you weigh the parts, fill "Measured each (g)" in the BOM sheet and download it as CSV. Then run `python apply_masses.py BOM.csv mjcf/biped_v7.xml`.

## Collision (made for falls and getting up)
- Each body's real shape is split into convex pieces (CoACD): 32 pieces per leg body and 33 for the torso, 289 in all.
  - The pieces stay within about 1–1.5 mm of the surface.
  - The lattice head is one hull, within 0.9 mm of it.
- The parts inside the head (shelf, debug-board holder) and the electronics have no collision.
- Legs collide with each other. The parent and child of a joint don't, which is MuJoCo's default.
- Contact: `priority="1"` on the robot's pieces, so their settings win over the floor's.
  - Robot: friction 0.5, `solref 0.004 1`.
  - TPU soles: friction 1.0, `solref 0.008 1`.
- Checked here:
  - The robot stands still for 3 s.
  - Falls forward, backward and sideways settle cleanly. The robot sinks at most 1.4–2.6 mm into the floor in front/back falls, and 5.8 mm in the side test only for an instant at t = 0.
  - Speed: about 10–12 k steps/s on one CPU core, which is 20–24× real time.
- For harder impacts: set `timestep="0.001"` and the robot's `solref` to `0.002 1`. It sinks only 0.5–1 mm, but runs at half the speed.

## Starting values to identify (they decide sim-to-real more than the shapes do)
These are the joint `damping`, `armature` and `frictionloss`, the actuator `kp`, and the friction values. Fit them to step tests on a real servo, the way the FRASA fall-recovery work did, and do that before training.

## Other routes (files included)
- **Onshape → onshape-to-robot**:
  1. Import `biped_v7_sim.step`. It has 9 sub-assemblies, one per body, red joint markers and an IMU marker.
  2. Make the torso the first instance, and fix it.
  3. Add revolute mates on the markers, named `dof_left_hip_roll` … `dof_right_ankle`.
  4. Add a mate connector `frame_imu` on the IMU marker.
  5. Give every part its mass from the BOM. The STEP carries no masses, and screws and cables are not in it.
  6. Run onshape-to-robot with `onshape/config.json`. It does the convex pieces, the servo settings and the IMU.
  7. It cannot set contact priority. In its `scene.xml`, give the floor `solref="0.004 1" solimp="0.9 0.95 0.001"`, or falls sink about 8 mm.
- **Fusion (ACDC4Robot add-in)**: it exports MJCF too, but you rebuild the joints by hand and it makes no convex pieces. It is no easier.
