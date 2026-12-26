# Juan on ROS 2 (`juan_ros`)

A ROS 2 port of the program that runs on Juan, the 43 cm, 8-servo walking robot. It is separate from the rest of the
repository: training (`biped_rl/`, `scripts/`) is untouched, and so is the robot's own program (`robot/`), which still
runs on its own with `python3 -m robot.dashboard`. The ROS nodes import that program's modules unchanged.

## Why this design

The walking policy was trained in simulation for one specific timing: a 50 Hz loop, a measured servo delay, a filtered
gyro, and observations checked against the simulator to ~1e-7. Splitting the sensor reads, the policy and the servo
writes into separate ROS nodes would add latency and jitter the policy never saw. So:

* **`juan_control`** is the one process that owns the servo buses, the IMU, the safety rules (temperature locks,
  joint-limit clamping, tilt stop, link timeouts) and the 50 Hz policy loop, using the robot's own code, so the timing
  is unchanged. ROS is its interface: topics, services, diagnostics. It also serves the existing web dashboard from
  the same process (port 8000), so the page keeps working alongside ROS.
* **`juan_camera`** runs the camera in its own process (respawned if it dies). Its frames reach the control node over
  a topic, so the dashboard's video, face greeting and person following keep working, and a camera stall or crash
  can't touch the walking.
* **`juan_voice`** runs the speaker in its own process the same way (chirps, chord speech, text to speech, sound
  files, the microphone test's play-back): a stuck audio device or a crashing speech program can't touch the walking.

This is the robustness ROS brings here: process isolation, standard messages, and the ROS tools (`ros2 bag`, RViz,
Foxglove, `rqt`, `teleop_twist_keyboard`/`teleop_twist_joy`), without re-deriving the control loop.

```
             /cmd_vel  /juan/gesture  /juan/say  /juan/action  services
                 │            │           │          │            │
                 ▼            ▼           ▼          ▼            ▼
 ┌──────────────────────────────────────────────────────────────────────┐
 │ juan_control  (robot/body.py + walker.py + personality.py, unchanged)  │──► /joint_states /imu/data
 │  servo buses · IMU · safety rules · 50 Hz policy · gestures · voice    │──► /juan/status /diagnostics
 │  following · face greeting · web dashboard :8000                       │
 └──────────────────────────────────────────────────────────────────────┘
                 ▲ /camera/image/compressed
 ┌───────────────┴──────┐        ┌──────────────────────┐
 │ juan_camera (respawn) │        │ juan_voice (respawn)  │◄── /juan/voice/request
 └──────────────────────┘        └──────────────────────┘──► /juan/voice/state
```

## Interfaces

| | Name | Type | What |
|---|---|---|---|
| pub | `/joint_states` | `sensor_msgs/JointState` | the 8 joints [rad], names as in `robot/joints.py` |
| pub | `/imu/data` | `sensor_msgs/Imu` | orientation (roll/pitch from gravity, integrated yaw), angular velocity; frame `base_link` (x forward, y left, z up) |
| pub | `/juan/status` | `std_msgs/String` | JSON: mode, message, gesture, alerts, walker (running, policy, command, ...) |
| pub | `/diagnostics` | `diagnostic_msgs/DiagnosticArray` | each servo (temperature, voltage, locked), IMU, Pi (temperature, throttling), walker |
| pub | `/camera/image/compressed` | `sensor_msgs/CompressedImage` | JPEG, from `juan_camera` |
| pub | `/juan/voice/request`, `/juan/voice/state` | `std_msgs/String` | JSON between `juan_control` and `juan_voice` |
| sub | `/cmd_vel` | `geometry_msgs/Twist` | `linear.x` forward m/s, `linear.y` sideways (+ left), `angular.z` turn (+ left); clamped, forward speed eased, zero after 0.5 s of silence |
| sub | `/juan/gesture`, `/juan/say` | `std_msgs/String` | a gesture name (`robot/gestures.py`), text to speak |
| sub | `/juan/action` | `std_msgs/String` | JSON `{"name": ..., "params": {...}}`: any action the dashboard has (`robot/actions.py`); reply on `/juan/action_result` |
| srv | `/juan/boot`, `/juan/start_walking`, `/juan/stop_walking`, `/juan/get_up`, `/juan/relax`, `/juan/stop_all` | `std_srvs/Trigger` | start walking and get up use the roles in `robot/policies/roles.json` unless `walk_policy` / `getup_policy` are set |
| srv | `/juan/follow`, `/juan/faces`, `/juan/emotions`, `/juan/playful`, `/juan/listen` | `std_srvs/SetBool` | the behaviours, on and off |

The safety rules stay in the robot's code. Nothing sent over ROS bypasses them: commands are clipped to the policy's
own ranges, and if every client goes quiet the walker stands after 2 s and stops after 6 s, as with the web page.

## Install

ROS 2 Jazzy (Ubuntu 24.04) or Humble (Ubuntu 22.04). On the Pi that means Ubuntu Server instead of Raspberry Pi OS;
check the servo serial ports, the IMU on I2C, the camera and audio there before trusting it with the robot.
On a Mac, ROS 2 runs through [RoboStack](https://robostack.github.io) (conda) or in Docker, which is enough for
`hardware:=fake` and `hardware:=sim`.

```bash
mkdir -p ~/ros2_ws/src && ln -s ~/juan_learns_to_walk/ros2/juan_ros ~/ros2_ws/src/juan_ros
cd ~/ros2_ws && colcon build --symlink-install && source install/setup.bash
export JUAN_REPO=~/juan_learns_to_walk        # where robot/ is (or pass -p repo:=...)
```
The robot's own Python dependencies (numpy, pyserial, smbus2, picamera2 on the Pi; OpenCV for the camera features)
are the same as for `python3 -m robot.dashboard`.

## Run

```bash
ros2 launch juan_ros robot.launch.py hardware:=fake     # anywhere: stand-in hardware, test-pattern camera
ros2 launch juan_ros robot.launch.py hardware:=sim      # a computer with MuJoCo
ros2 launch juan_ros robot.launch.py                    # on the robot
```
Then, from any machine on the network:
```bash
ros2 service call /juan/boot std_srvs/srv/Trigger
ros2 service call /juan/start_walking std_srvs/srv/Trigger
ros2 run teleop_twist_keyboard teleop_twist_keyboard              # drive with the keyboard
ros2 topic pub --once /juan/gesture std_msgs/msg/String "{data: bow}"
ros2 service call /juan/follow std_srvs/srv/SetBool "{data: true}"
ros2 topic echo /diagnostics
ros2 bag record /joint_states /imu/data /cmd_vel /juan/status    # a walk, for later
```
The web dashboard is still on `http://<robot>:8000`.

To start it at every boot and power off from the page (Status tab → Power off Juan, which copies the walk logs to
the computer first if it is on the network): `./scripts/pi_autostart.sh --ros <user>@<your-mac>.local:<repo>/robot/logs/`
on the Pi, once, after the workspace is built ([docs/robot.md](../docs/robot.md)).

## Also in the package
* `juan_bridge` + `launch/llm.launch.py`: the same topics for a robot running the plain dashboard, over its HTTP API
  (no change on the robot at all).
* `juan_llm_driver`: plain-language driving with a language model running on your own computer (Ollama or any
  OpenAI-compatible local server); answers are checked against a fixed menu of steps with clamped speeds
  (`juan_ros/plan.py`). For later.

## Tests and status

`test/` runs without ROS (27 tests): the state conversions, the core on the fake robot (built as the dashboard builds
it; a policy started and steered by `/cmd_vel` logic), the camera and voice hand-overs (the dashboard's own voice
actions go through the voice node's requests), the dashboard client against a real `--fake` dashboard, and the plan
checker.
```bash
PYTHONPATH=ros2/juan_ros python -m pytest ros2/juan_ros/test -c /dev/null      # from the repository, in its venv
```
`test/ros_smoke_test.sh` runs the nodes under a real ROS 2 install on the fake robot and checks every interface from
outside. Passed on ROS 2 Jazzy (RoboStack on macOS, Python 3.14), Dec 3 2026: all three nodes up; joint states,
IMU, camera at 10 frames/s, diagnostics; boot and start_walking; `/cmd_vel` reaching the walker (`command_source:
ros`); speech through the voice node; a gesture; the generic action topic; a behaviour switch; the web dashboard
answering from the control process; the camera node respawned after being killed; no errors in the launch log.

**Not yet tested:** `hardware:=sim`, and anything on the robot (Ubuntu + ROS 2 on the Pi). Then compare the walker's
loop timing (`tick_ms` in the walk logs) with `python3 -m robot.dashboard`: it should match, since the loop is the
same code in the same kind of process.

## Next
* The microphone (voice commands) in its own process too; it stays in the control node for now, and only listens
  when voice commands are switched on.
* A URDF of Juan for `robot_state_publisher` and RViz (from `biped_v7_mujoco`).
* `ros2_control`: the control node's loop as a hardware interface + controller, if other ROS controllers are wanted.
* An `rclpy` launch test (`launch_testing`) in place of the smoke-test script, for CI.
* The language-model driver on top of `/cmd_vel` and the gestures.
