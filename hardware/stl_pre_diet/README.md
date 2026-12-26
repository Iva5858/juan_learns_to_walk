# Pre-diet print files

Juan as first designed, before the leg shells went on a diet: solid hip, thigh and shin shells that cover the
servos, and a closed, vented head cover instead of the lattice. These were replaced on Nov 2, 2026 by the
generative-design shells in [../stl/](../stl/), which are what the robot uses now and what every walking policy
was trained on.

13 binary STL files, in millimetres, laid on their largest flat face (the shells on their split face, the head
cover on its top). Made by [`scripts/model/export_pre_diet.py`](../../scripts/model/export_pre_diet.py) from the
October CAD export in git history (`juan/assets/` before commit `ea8c9d9`), not freshly exported from the CAD.

| File | Part | Solid volume | Current part's |
|---|---|---|---|
| `1a_hip_inboard_pre_diet_LEFT`, `R1a…_RIGHT` | hip shell, inboard | 47.4 cm³ | 28.1 cm³ |
| `1b_hip_outboard_pre_diet_LEFT`, `R1b…_RIGHT` | hip shell, outboard | 58.7 cm³ | 35.9 cm³ |
| `2a_thigh_inboard_pre_diet_LEFT`, `R2a…_RIGHT` | thigh shell, inboard | 69.7 cm³ | 21.9 cm³ |
| `2b_thigh_outboard_pre_diet_LEFT`, `R2b…_RIGHT` | thigh shell, outboard | 77.5 cm³ | 28.0 cm³ |
| `3a_shin_inboard_pre_diet_LEFT`, `R3a…_RIGHT` | shin shell, inboard | 67.1 cm³ | 21.4 cm³ |
| `3b_shin_outboard_pre_diet_LEFT`, `R3b…_RIGHT` | shin shell, outboard | 74.9 cm³ | 27.7 cm³ |
| `9_head_cover_pre_diet` | closed head cover | 90.8 cm³ | 48.4 cm³ (lattice) |

Everything else (feet, soles, pelvis, head tray and shelf, battery door, holders) is the current part in
[../stl/](../stl/). Print settings as there.

## Before printing

- **Not printed from these files, not tested together with the current parts.** The meshes are the simulator's copy
  of the October CAD. The current shells kept the servo mounts, but the pairing with the current feet (v4, M3
  horn holes) and pelvis (v6) is unchecked: the old shells may have the earlier horn holes. Check each part's fit in
  the slicer and print one joint first.
- **Heavier.** The solid volume of one leg's shells is 395 cm³ against 163 cm³ now (2.4×). What that weighs printed
  depends on walls and infill: slice them to see. The walking policies were trained on the lighter legs; a much
  heavier robot needs its weights in `biped_v7_mujoco/measured_weights.json` and a check in the simulator, or
  retraining, before walking.
- **Mesh resolution** is the CAD export's (16,000–35,000 triangles per part): curved surfaces print slightly faceted.
- Some parts may need supports under overhangs; check in the slicer.

Same license as the rest of the hardware: CC BY-NC 4.0.
