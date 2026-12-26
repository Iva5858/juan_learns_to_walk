# Build your own Juan

Juan is 43 cm tall and weighs 1694 g with batteries. It is made of 8 bus servos, a Raspberry Pi 4, an IMU, a camera
and about 850 g of printed PLA. This page lists what to buy, what to print and how it goes together. After that,
[docs/bringup.md](../docs/bringup.md) takes the robot from first power-on to walking, step by step.

| File | What |
|---|---|
| [bom.csv](bom.csv) | Every bought part: quantity, unit price, pack sizes, low and high prices seen, where each price came from |
| [printed_parts.csv](printed_parts.csv) | Every printed part on the robot: quantity, sliced weight, material, infill, STL file |
| [stl/](stl/) | The print files (24 STL, in millimetres) and the print settings |
| [stl_pre_diet/](stl_pre_diet/) | The first design's solid leg shells and closed head cover, before the generative-design diet (13 STL; untested with the current parts) |
| [juan_full_robot.stl](juan_full_robot.stl) | The whole robot as one mesh, for a look in GitHub's 3D viewer (not for printing) |

The editable CAD is not published, only the STLs. The simulation models are in [juan/](../juan/) (the October
design, the default for training) and [biped_v7_mujoco/](../biped_v7_mujoco/) (the current design).

## Cost

| | USD |
|---|---|
| Parts on one robot, at December 2026 prices ([bom.csv](bom.csv)) | **614** (459–830 from the cheapest to the dearest source) |
| The same, bought in whole packs (100 inserts, 100 screws, a 5-pack of microphones, ...) | 659 |
| The main parts only: servos, Pi, batteries, PLA, camera, IMU, servo board, wires (the project video's $515) | about 515 |

Not included: a 3D printer, a soldering iron, a LiPo charger, the computer that trains, shipping and tax. The 8 servos
are about half the cost. The Pi 4 is priced at its $100 list price after the 2026 price rises; it was $55 before.

## Bought parts

| Part | Qty | For |
|---|---|---|
| Hiwonder HTD-35H serial bus servo (35 kg·cm at 11.1 V) | 8 | the joints: hip roll, hip pitch, knee, ankle on each leg. IDs 1–4 are the left leg, 5–8 the right |
| 25T aluminium disc horn, M3 | 16 | two per servo, replacing the plastic horns |
| Hiwonder BusLinker V2.2 (TTL/USB debug board) | 1 | all 8 servos on one serial bus, USB to the Pi; takes the servo battery |
| Raspberry Pi 4 Model B + micro SD card | 1 | runs the policy at 50 Hz and the web dashboard |
| Adafruit LSM9DS1 IMU (3387) | 1 | gravity direction and turn rate for the policy (I2C, address 0x6B) |
| Raspberry Pi Camera Module v2.1 | 1 | the dashboard's live picture, following people, faces (optional) |
| LiPo 3S 2200 mAh, XT60 | 1 | servo power, 11.1–12.6 V |
| LiPo 3S 650 mAh, XT30 + LM2596 regulator | 1 each | Pi power: the 3S pack down to 5.1 V |
| INMP441 I2S microphone, MAX98357A I2S amplifier, 20 × 30 mm speaker | 1 each | voice and voice commands (optional) |
| M2 brass heat-set inserts, M2 × 8 and M2 × 12 socket-head screws | about 63, 60, 3 | the printed shells |
| M3 screws for the horns, about 6 mm | 64 | 4 per horn |
| Wiring: XT60 and XT30 pigtails, a USB-A to USB-C cable cut for the Pi's power, a short USB-A to mini-USB cable, servo-lead wire, Dupont jumpers | | |

Prices, pack sizes and sources for each are in [bom.csv](bom.csv).

## Printed parts

The STL files and print settings: [stl/](stl/). PLA for everything except the soles (and the optional helmet), which
are TPU 95A: 0.2 mm layers, 4 walls, 5 top and 5 bottom layers, 25 % gyroid infill, no supports except under the
feet's rolled edges and fork ears. Each leg part has a left and a right file. Every joint is two printed shells clamped
around a servo, held by M2 screws in heat-set inserts. The leg shells are generative-design parts (Fusion generative
design): the software was given the servo mounts and the loads and grew the lightest shape that carries them, which
also made room for the joints' range of motion.

| Part | Qty | g each | STL (in [stl/](stl/)) |
|---|---|---|---|
| Hip shells, inboard and outboard | 2 + 2 | 24.6, 31.6 | `1a_hip_inboard_GD_v10_*`, `1b_hip_outboard_GD_v10_*` |
| Thigh shells, inboard and outboard (M3 horn holes) | 2 + 2 | 23.9, 28.6 | `2a_thigh_inboard_GD_v11_M3_*`, `2b_thigh_outboard_GD_v11_M3_*` |
| Shin shells, inboard and outboard (M3 horn holes) | 2 + 2 | 23.5, 28.4 | `3a_shin_inboard_GD_v11_M3_*`, `3b_shin_outboard_GD_v11_M3_*` |
| Feet (M3 horn holes) | 2 | 41.7 | `4_ankle_foot_LEFT_v4_M3`, `R4_ankle_foot_RIGHT_v4_M3` |
| Rolled soles, TPU 95A, screwed under the feet (a convex rocker, 113 × 68 mm) | 2 | 23.2 | `4s_sole_v4_rolled_TPU_*` |
| Pelvis: both battery bays, the hip-roll servo mounts, 4 harness eyelets | 1 | 264.8 | `5_pelvis_v6_M3` |
| Battery door (slides in) | 1 | 12.7 | `6_slide_door` |
| Head tray (servo board, regulator), head shelf (Pi, IMU, camera, microphone, speaker), lattice head cover | 1 each | 50.6, 43.5, 59.2 | `7_head_tray_v4`, `8_head_shelf_v4`, `9_head_cover_lattice_v2` |
| BusLinker holder, amplifier holder | 1 each | 9.1, 3 | `10_debug_board_holder`, `11_amp_holder` |
| Optional: TPU bumper helmet for the head and torso | 1 | 44 | `12_tpu_helmet_TPU_optional` |

About 850 g of PLA and 46 g of TPU in all, a little under one spool of PLA. The whole robot as one mesh, to look at
in GitHub's 3D viewer: [juan_full_robot.stl](juan_full_robot.stl).

## Assembly notes

- **Before a horn goes on, center the servo.** `python3 -m robot.center_servos` (on the Pi, dashboard stopped) moves
  each leg servo to the middle of its range and holds it there while the horn goes on straight. A horn put on
  off-center costs range on one side. After re-horning, `robot/carry_limits.py` carries the old calibration over.
- **Set the servo IDs before assembly**, one servo at a time with only that servo on the bus: left leg 1–4, right leg
  5–8, each in the order hip roll, hip pitch, knee, ankle.
- **Heat-set the inserts** into the shells with a soldering iron before closing them around a servo.
- **Soles:** screwed under the printed feet.
- **Mass matters:** the simulator's robot weighs 1694 g (weighed by groups, Nov 17). A build much heavier or
  lighter, or with its weight elsewhere, should be weighed and the model updated (the weights in
  `biped_v7_mujoco/measured_weights.json`, then `scripts/model/build_v7.py`) before training on it.

## Wiring

- **Servos:** one bus cable per leg, daisy-chained through the 4 servos of that leg, both into the BusLinker. The
  BusLinker's screw terminal takes the servo battery (XT60), and USB goes from the BusLinker to the Pi. Check the
  polarity at the first servo of each chain before switching on.
- **IMU:** 4 wires to the Pi's header: 3.3 V, GND, SDA (pin 3), SCL (pin 5). Enable I2C at 400 kHz.
- **Camera:** ribbon cable to the Pi's CSI port.
- **Pi power:** the 650 mAh pack through the LM2596 regulator, set to 5.1 V, into the Pi's USB-C. `vcgencmd
  get_throttled` must read `0x0`.
- **Audio (optional):** the I2S microphone and amplifier on the Pi's I2S pins; their wiring is not documented yet.

Tools for bring-up: a multimeter, a phone inclinometer app, a set square, a way to hang the robot with its feet off
the ground, a kitchen scale.

## Next

1. [docs/bringup.md](../docs/bringup.md): software on the Pi, the self-test, calibration in the dashboard, first
   motions with the robot hanging, then standing and walking.
2. [docs/robot.md](../docs/robot.md): the dashboard and everything it can do.
3. [docs/training.md](../docs/training.md): training your own policies, and fitting the servo model to your robot's
   own walking logs, which is what made the simulator predict the real robot.

## Known differences

- The CAD's IMU part is a BNO055 stand-in; the robot uses an LSM9DS1.
- The servo datasheet says 3.4 N·m and 5.8 rad/s at 11.1 V. Fitted to the robot's own logs, they deliver 3.2 N·m and
  4.3 rad/s, 70–90 ms from command to motion. The simulator trains on the fitted numbers.
