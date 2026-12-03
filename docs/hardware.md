# Hardware: the parts

What Juan is made of, collected from what the repo already states: the CAD export ([juan/robot.xml](../juan/robot.xml),
meshes in `juan/assets/`), the part masses in [scripts/model/postprocess_onshape.py](../scripts/model/postprocess_onshape.py)
(`MASS_RULES`, "BoM v3"), the robot code ([robot/](../robot/)) and the bring-up checklist ([bringup.md](bringup.md)).
Quantities are the part's instances in `juan/robot.xml` (visual copies; the collision copies are not counted).
Masses are the BoM's, in grams per part. Prices and shop links are not in the repo.

Whole robot: 43 cm tall, **1627 g** on a scale, batteries in (`postprocess_onshape.py --total-mass`, 2026-11-07;
the BoM alone came to ~1.88 kg, the difference is taken off the torso prints).

## Electronics

| Part | Qty | What it is for | Mass (g) | Source | Price, link |
|---|---|---|---|---|---|
| Hiwonder HTD-35H serial bus servo | 8 | the joints: hip roll, hip pitch, knee, ankle per leg; IDs 1–4 left leg, 5–8 right | 64 | `htd_35h_servo_body`; README; robot/hiwonder.py; docs/robot.md | **[owner: fill in]** |
| HTD-35H aluminium horn | 16 | 2 per servo | 1.95 | `htd_35h_horn`; postprocess_onshape.py | **[owner: fill in]** |
| Hiwonder BusLinker (USB debug board, CH340, USB id `1a86:7523`) | 1 | all 8 servos on one serial bus, USB to the Pi | 8 (board and parts) | `debug_board_holder__buslinker_case_v2`, `circuit_board_40_x_25`; robot/selftest.py; bringup.md 1.6 | **[owner: fill in]** |
| Raspberry Pi 4 Model B | 1 | runs the policy at 50 Hz and the dashboard | 47 | `raspberry_pi_4_model_b`; README | **[owner: fill in]** (RAM size not in the repo) |
| LSM9DS1 IMU (accelerometer + gyro; magnetometer unused), I2C at 0x6B (0x6A on some boards) | 1 | gravity direction and gyro for the policy | 3 | robot/imu.py; bringup.md 1.3; the CAD part is named `adafruit_bno055_imu` **[owner: confirm]** | **[owner: fill in]** |
| Raspberry Pi Camera v2.1 (IMX219) | 1 | the dashboard's live picture, optional IMU stabilization | 3 | `pi_camera_v2_1`; robot/selftest.py; robot/camera.py | **[owner: fill in]** |
| 3S LiPo 2200 mAh 50C (Ovonic) | 1 | servo power, 11.1–12.6 V | 179 | `battery_3s_2200_mah__motors`; postprocess_onshape.py; bringup.md 2 | **[owner: fill in]** |
| 3S LiPo 650 mAh (Ovonic) | 1 | Pi power, through the regulator | 59 | `battery_3s_650_mah__pi`; postprocess_onshape.py | **[owner: fill in]** |
| LM2596 step-down regulator | 1 | 3S pack to 5 V for the Pi (5.0–5.25 V at the Pi) | 11 | `lm2596_regulator`; bringup.md 1.5, 7.3 | **[owner: fill in]** |
| Servo leads with plugs | 2 chains (one per leg), 14 segments in the CAD | the servo bus | 13.1 in all | `servo_bus_lead__*`, `lead__*`, `lead_in_from_*`, `trunk_lead_*` | **[owner: fill in]** |
| Cables and plugs: USB-A to the BusLinker, USB-C regulator to Pi, camera ribbon, 4 IMU wires to the Pi header, battery leads, XT30 pair, XT60 pair | 1 each | power and data | 37.2 in all | `usb_cable__debug_board_to_pi`, `usb_c_power_cable__regulator_to_pi`, `camera_ribbon_*`, `imu_wires_*`, `xt30_pair`, `xt60_pair` | **[owner: fill in]** (which pack has which connector is not in the repo) |
| USB speaker, USB microphone | optional | the voice (robot/sound.py) and voice commands (robot/voice_commands.py) | – | those files' docstrings; not in the CAD | **[owner: confirm whether Juan has them]** |

## 3D-printed parts

Each leg part exists as a left and a mirrored right copy. Masses are the slicer's, as printed (2026-11-07); the torso
prints are scaled to the weighed total. Materials: only the soles are named in the repo (TPU 95A); the rest
**[owner: fill in]** (filament, printer settings beyond the infill below).

| Part (mesh in `juan/assets/`) | Qty | What it is for | Mass (g) | Price, link |
|---|---|---|---|---|
| `1a_hip_inboard`, `1b_hip_outboard` | 2 each | hip | 22.8, 29.8 | **[owner: fill in]** |
| `2a_thigh_inboard`, `2b_thigh_outboard` | 2 each | thigh | 22.3, 27.1 | **[owner: fill in]** |
| `3a_shin_inboard`, `3b_shin_outboard` | 2 each | shin | 21.9, 26.8 | **[owner: fill in]** |
| `4_ankle_foot` | 2 | ankle and foot | 41.7 | **[owner: fill in]** |
| Rolled TPU sole (not a mesh; modelled as a box by postprocess_onshape.py) | 2 | the foot's contact, a convex rocker 113 × 68 mm | 23.2 | **[owner: fill in]** |
| `5_pelvis` | 1 | torso | 265.8 (sliced; printed lighter) | **[owner: fill in]** |
| `6_battery_door` | 1 | battery compartment door | 14.7 | **[owner: fill in]** |
| `7_head_tray`, `8_head_shelf`, `9_head_cover` (lattice) | 1 each | head | 45.3, 38.2, 50.9 | **[owner: fill in]** |

Print settings named in the BoM comment: 4 walls; 25 % infill for the legs and feet, 20 % for the pelvis, 15 % for
the head. The legs are generative-design parts.

## Fasteners

| Part | Qty (CAD) | Mass (g) | Price, link |
|---|---|---|---|
| M2 heat-set insert | 55 | 0.12 | **[owner: fill in]** |
| M2 × 8 socket head screw | 52 | 0.27 | **[owner: fill in]** |
| M2 × 12 socket head screw | 3 | 0.35 | **[owner: fill in]** |
| M2 × 5 horn screw (in the servo bag) | 64 | 0.15 | – |

## Wiring

From [bringup.md](bringup.md) and the CAD's cable names:
- **Servos:** one bus lead per leg, daisy-chained through the 4 servos of that leg, both into the BusLinker; the
  BusLinker's screw terminal takes the servo battery; USB from the BusLinker to the Pi. Check the polarity at the
  first servo of each chain before powering on.
- **IMU:** 4 wires to the Pi's header: 3.3 V, GND, SDA (pin 3), SCL (pin 5); I2C enabled at 400 kHz.
- **Camera:** ribbon cable to the Pi's CSI port.
- **Pi power:** the 650 mAh pack through the LM2596 regulator, USB-C into the Pi. `vcgencmd get_throttled` must
  read `0x0`.
- **Tools for bring-up:** a multimeter, a phone inclinometer app, a set square or protractor, a way to hang the robot,
  a kitchen scale.

## Known inconsistencies

- The CAD's IMU part is named `adafruit_bno055_imu`, while the code and bring-up use an LSM9DS1. **[owner: confirm]**
  whether the CAD shows a stand-in board.
- The servo numbers in the README (3.4 Nm, 5.8 rad/s at 11.1 V) are the datasheet's; the simulator's fitted servo
  model uses 3.2 Nm and 4.3 rad/s (biped_rl/robots/juan.py).
- [training.md](training.md#randomized-every-episode) gives the randomized mass as 1.65–2.25 kg, and the comment
  in `env_cfg.py` (`mass_scale`) assumes a 1.75 kg model; the randomization is a scale on the model's mass, and
  the model is now 1627 g. **[owner: confirm]** the range meant.
