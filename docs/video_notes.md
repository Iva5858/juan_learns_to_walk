# Video notes

Facts and numbers for the project video, with where each comes from. Written 2026-12-13. Speeds, weight and the
current policies are in the [README](../README.md).

## Training totals

| | |
|---|---|
| Runs trained | **287** (every run in `runs/HISTORY.md`, `runs/INDEX.md` and the `run.json` files, without the `_best` / `_atNM` copies and smoke tests). By generation: early 7, v1–v6 1 each, v7 82, v7 joint-range pilot 11, v8 31, v9 13, v10 50, v11 28, v12 2, v13 8, getup 47, hop 2 |
| Logs | `runs/logs/` holds 162 log files, 128 of them with training output. Most logs and checkpoints from before 2026-12-04 were deleted in a cleanup, so the logs alone undercount the runs |
| Simulated steps | **8.1 billion** counted (211 runs with a recorded step count); the other 76 runs have none, and at the median size of their generation they add about 1.8 billion: **about 10 billion in all** |
| Simulated time | One step is 20 ms of robot time (50 Hz control): 8.1 billion steps = **5.1 years** of simulated walking (about 6.3 years with the estimate) |
| Training time | **128 h** measured for the 112 runs with start and finish times (5.07 billion steps, 11,000 steps/s on average). All runs at that rate: **about 250 h**, roughly 10 days of computing. The earliest runs were slower (3,500 steps/s in October), so the real figure is somewhat higher |
| Machine | One laptop: Apple MacBook Pro, M5 Pro (18 CPU cores), 48 GB. CPU only: MuJoCo physics in 36 worker processes, PPO (Stable-Baselines3, PyTorch) on the CPU. No GPU, no cloud |
| Span | First run 2026-10-06; latest 2026-12-12 |

## The biggest failures, in order

1. **Rewarding symmetry made a skip (Oct 11).** A reward for left-right symmetric motion bent the gait into a skip.
   Fix: symmetry by construction. The network averages its action with the mirrored action for the mirrored
   situation, so neither leg can be favoured and no reward for it is needed.
2. **A servo model from bench tests made the robot rock (Oct 24).** Policies trained on servos measured one at a time
   on the bench (3.0 rad/s, low stiffness) rocked and chattered on the robot. Fix: replay the robot's own walking logs
   in the simulator and fit the servos to them (about 5x stiffer than the bench numbers, 70–90 ms from command to motion), and low-pass the
   gyro at 4 Hz, because the servos' buzz was shaking the policy's input. The next policy walked at 0.20 m/s (Oct 25).
3. **Getting up worked in simulation and failed on the robot (Nov 7).** The simulated robot was 260 g too heavy, had
   simplified legs, and a bug capped the servo delay at 40 ms where the robot has 60–80. Fix: robot re-weighed
   (1627 g), legs modelled as boxes, the delay bug fixed, getup retrained. On the robot it still does not get up
   (2 tries, Dec 11).
4. **Learning from zero ended in standing still (Dec 4–5).** Every from-scratch run became a statue or a shuffle:
   standing earned the most reward with the fewest falls. Fix: the real servo delay from the first step, a penalty
   for standing on a walk command and a bonus near the commanded speed, and the other penalties faded in from 1%
   of their weight. It then learned to walk forward, backward and sideways on the nominal robot, which the
   fine-tuned line had never managed.
5. **The fastest walker fell on the real servos (Dec 10–11).** The speed policy reached 0.51 m/s on the datasheet
   servos and fell within 3 s on the servo model fitted to the robot. Retrained on the fitted servos (0.40 m/s), it
   ran 0.32 m/s on average on the robot but fell in 8 of 9 runs: it had trained on one exact robot. Fix: randomized
   physics and 60–100 ms delay (Dec 12): in simulation it now falls as often as the walk policy. Not yet tried on
   the robot.

Also: v11 (Nov 5–12), trained for speed alone with only a "go" command, never learned to stand still. On the robot
any forward command means go and zero hands control back.

## The first walk on the robot

**2026-10-23, `juan_v7_8_best`: it walked on the first try.** No single change made it work: the robot ran the
policy as trained. It veered, stumbled and was slower than commanded, on bare PLA feet. What it relied on was in
place before: training on randomized physics with servo delay, gear slack, sensor bias and shoves (Oct 11–14), and an
export to numpy checked step by step against the simulator (Oct 23). The change that turned it into a usable walk
was the servo model fitted to the robot's logs plus the gyro filter (failure 2 above): 0.20 m/s on Oct 25.

## Dates

| | |
|---|---|
| First walk in simulation | **2026-10-07** (`walk_v3`: walked 7.18 m in its evaluation video; first runs Oct 6) |
| First steps on the robot | **2026-10-23** (`juan_v7_8_best`) |
| Servo model fitted to the robot | **2026-10-24** (stiffness and 70–90 ms delay, from walking logs); **2026-11-10** (speed 4.3 rad/s, torque 3.2 Nm, braking, from getup logs); every run trains on it since **2026-12-10** |
| The 0.45 m/s run | **2026-12-11**, `juan_v7_55_speed_fitted_at5M` on the robot: 0.455 m/s at its fastest over a short stretch of the video (about 0.38 m/s after correction), 0.32 m/s average over the taped track; it fell after it |

## Clips

Rendered in MuJoCo from the trained policies, 1920x1080, 25 fps, H.264. In `out/video/` (not in git), made by the
scripts in `out/video_tools/` (not in git; `python out/video_tools/<name>.py` re-renders one). Simulation runs on the
servo model fitted to the robot unless noted.

| File | Length | What |
|---|---|---|
| `early_fails_01.mp4` | 3.6 s | From scratch, 2 million steps, with training's random exploration: fell after 3.2 s |
| `early_fails_02.mp4` | 1.5 s | 2 million steps: fell after 1.1 s |
| `early_fails_03.mp4` | 2.6 s | 4 million steps: fell after 2.1 s |
| `early_fails_04.mp4` | 2.6 s | 4 million steps: fell after 2.2 s |
| `early_fails_05.mp4` | 2.4 s | 6 million steps: fell after 2.0 s |
| `early_fails_06.mp4` | 4.5 s | 6 million steps: stood still, 10 cm in 4 s |
| `early_fails_07.mp4` | 2.4 s | 8 million steps: fell after 2.0 s |
| `early_fails_08.mp4` | 4.5 s | 8 million steps: stood still, 12 cm in 4 s |
| `generations.mp4` | 30.0 s | One camera, same start, forward 0.3 m/s, 3 s each: from scratch at 2, 6, 10, 16, 22, 26, 40, 58 million steps (2M falls), then the walk policy (497 million steps) and the speed policy (633 million); step count burned in |
| `grid.mp4` | 8.0 s | 16 copies of the walk policy at once, each on a differently randomized robot with its own command; 13 of 16 stay up |
| `reward_curve.mp4` | 4.5 s | Reward per episode vs. training steps of the from-scratch walker (0–58 million), drawn on over 3 s; the drop at 30 million is where training got harder (gait rewards, randomized physics, shoves), marked |
| `silhouette_current.png` | still | Current model (biped_v7_mujoco), flat black side view, straight legs, on white |
| `silhouette_current_transparent.png` | still | The same on a transparent background |
| `silhouette_old_2026-10-11.png` | still | The old model (`juan/` as first committed, Oct 11: the v7 line's robot), same view and scale, on white. The v1–v6 models (Oct 6–8) predate git |
| `silhouette_old_2026-10-11_transparent.png` | still | The same on a transparent background |
| `sim_twin.mp4` | 10.0 s | The walk policy on a table, handheld-phone framing from above and to the side; forward, then a gentle left turn |
| `speed_track.mp4` | 4.5 s | The speed policy (`juan_v7_55_speed_fitted_at5M`) on a 1 m taped track from a standing start: 1 m in 2.90 s (0.34 m/s average including the start), timer burned in |
| `getup_sim.mp4` | 10.1 s | `juan_getup_42_settle` from lying face down (up by 1.6 s), handed to the walk policy as the robot does it (at 5.1 s), which stands 1 s and walks; labelled "simulation". Nominal robot; second start tried |
