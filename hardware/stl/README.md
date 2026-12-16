# Print files

Every printed part of Juan as it is now: 24 binary STL files, in millimetres. Quantities, weights and materials:
[../printed_parts.csv](../printed_parts.csv). Bought parts and assembly: [../README.md](../README.md). The whole robot
as one mesh, for a look in GitHub's 3D viewer (not for printing): [../juan_full_robot.stl](../juan_full_robot.stl).

| File | Part | Material |
|---|---|---|
| `1a_hip_inboard_GD_v10_LEFT`, `1b_hip_outboard_GD_v10_LEFT` | left hip: two shells around the hip-roll and hip-pitch servos | PLA |
| `2a_thigh_inboard_GD_v11_M3_LEFT`, `2b_thigh_outboard_GD_v11_M3_LEFT` | left thigh, around the knee servo; M3 horn holes | PLA |
| `3a_shin_inboard_GD_v11_M3_LEFT`, `3b_shin_outboard_GD_v11_M3_LEFT` | left shin, around the ankle servo; M3 horn holes | PLA |
| `R1a…`, `R1b…`, `R2a…`, `R2b…`, `R3a…`, `R3b…` `_RIGHT` | the same six shells for the right leg | PLA |
| `4_ankle_foot_LEFT_v4_M3`, `R4_ankle_foot_RIGHT_v4_M3` | feet; M3 horn holes | PLA |
| `4s_sole_v4_rolled_TPU_LEFT`, `R4s_sole_v4_rolled_TPU_RIGHT` | rolled soles, screwed under the feet | TPU 95A |
| `5_pelvis_v6_M3` | pelvis: both battery bays, the hip-roll servo mounts, 4 harness eyelets | PLA |
| `6_slide_door` | slide-in battery door | PLA |
| `7_head_tray_v4` | lower electronics deck: servo debug board, 5 V regulator | PLA |
| `8_head_shelf_v4` | upper deck: Pi 4, LSM9DS1 IMU, camera, microphone, speaker | PLA |
| `9_head_cover_lattice_v2` | lattice (Voronoi) head cover | PLA |
| `10_debug_board_holder` | holder for the BusLinker servo debug board | PLA |
| `11_amp_holder` | holder for the MAX98357A amplifier, glued to the shelf | PLA |
| `12_tpu_helmet_TPU_optional` | optional stretch-on bumper frame for the head and torso | TPU 95A |

"GD" means generative design: the shells were reshaped with Fusion generative design to save weight. `v10`, `v11`
and `v4` are the part's version; earlier versions are not included.

## Print settings

**PLA parts:** 0.2 mm layers, 4 walls, 5 top and 5 bottom layers, 25 % gyroid infill. No supports, except the feet:
paint tree supports under the rolled edges and the fork ears.

**TPU helmet (optional):** 0.2 mm layers, 2 walls, 3 top and 3 bottom layers, 8 % gyroid infill, no supports, top of
the head on the plate, as in the file.

**Orientation:** most files are already in print orientation. Check each one in your slicer.
