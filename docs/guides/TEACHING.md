# Teaching the SO-101 through the wheel

> Historical commands for retired experiments use [the original checkout](https://github.com/dinetekbot/DriveArm/tree/3ddc38b). For current commands, see the [launcher guide](../RUNNING.md).

Issue 13 · [12-second comparison](../../docs/teaching/sweep.mp4) · [Sweep metrics](../../docs/teaching/sweep.json) · [Bend metrics](../../docs/teaching/bends.json)

[![Simultaneous cockpit views and wheel measurements](../../docs/teaching/sweep.jpg)](../../docs/teaching/sweep.mp4)

The left view shows a motor on the wheel moving the passive arm. On the right
the SO-101 moves the unpowered wheel. The comparison uses the same simulation
time for both views. The graph includes the initial direct replay in pink.
Only the renderer assigns recorded positions to a display state. The
experiments use force-driven integration from fresh resets.

## Run offline

Use Python 3.11 and the [existing Cyberwave export setup](../STORY.md#prepare-the-arm-once).
The roadster uses the six servos and meshes in that SO-101 export. Run from
the repository root with the existing virtual environment or create one first.

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/teaching.py
python -m unittest -v tests.test_teaching tests.test_vehicle
```

The optional renderer needs FFmpeg with libx264 and OpenCV. Skip installation
if cv2 is already available. It writes an MP4 and a matching JPEG beside it.

```bash
python -m pip install -c requirements.txt opencv-python-headless==4.14.0.94
MUJOCO_GL=egl python render_teaching.py
MUJOCO_GL=egl python render_teaching.py --profile bends --output outputs/teaching/bends.mp4
```

## Physical experiment

The experimental MJCF variant exists in memory. The roadster builder,
appearance, actuator tuning, contacts, damping, joint limits and existing
hand-to-peg equality constraint remain intact. The secured grasp models
an already attached hand. It does not test grasp acquisition or slipping.

- **Teaching** disables all six position servos using MuJoCo's actuator group
  mask. Setting their targets to zero alone would still produce restoring
  torque. A unit-gear wheel motor applies 4 times angle error minus 0.32
  times angular velocity, capped at ±0.45 N·m. The grip backdrives the arm.
- **Active reproduction** disables the wheel motor. At 10 Hz each servo
  receives the corresponding measured angle from 100 ms later in the teaching
  run. Each target lasts 50 physics steps. Future measurements are offline
  labels. No future observations are required by an executing servo.
- **Both modes** keep the original ground drive at a ramped 0.45 m/s and
  derive Ackermann steering only from the measured handwheel angle. Actuator
  forces are checked at each 2 ms step. Modes are selected per run on a
  shared model, with separate data for every run. No mid-drive switch was tested.

Each 12 s trial travels about 4.60 m. The sweep has two sinusoidal cycles
at ±0.26 rad. The bends use unequal holds and smooth reversals with extrema
−0.24 and +0.29 rad. Both are deterministic, without human input or visual expert.

## Measurements

MuJoCo 4.1.0, NumPy 2.4.6. Values compare replay to the **measured teaching
trajectory** at identical times. Vehicle error is planar chassis displacement.

| Profile | Replay | Wheel MAE / peak (rad) | Lag (ms) | XY RMS / peak / final (mm) | Max grasp gap (mm) |
|---|---|---:|---:|---:|---:|
| Sweep | Direct | 0.01431 / 0.02901 | 78 | 17.74 / 32.95 / 31.93 | 0.00716 |
| Sweep | Corrected | 0.00142 / 0.00789 | 0 | 3.15 / 6.77 / 6.77 | 0.00767 |
| Bends | Direct | 0.00985 / 0.03794 | 74 | 5.69 / 12.16 / 4.42 | 0.00746 |
| Bends | Corrected | 0.00091 / 0.00888 | 0 | 0.79 / 1.42 / 1.30 | 0.00824 |

Lag minimizes RMS mismatch over shifts from −250 to +250 ms on a common
interior window. Resolution is 2 ms. Zero means the best overall shift was
zero. Local transient errors remain. The teaching motor itself lagged the
requested wheel reference by 132 ms on the sweep and 126 ms on bends.

Teaching peak wheel torques were 0.114 and 0.132 N·m. Arm force was zero
throughout teaching and wheel motor force zero throughout active runs.
No limited joint crossed its range. Minimum remaining margin was 0.174 rad.
Peak corrected arm torque was 0.803 and 1.004 N·m respectively, higher
than the direct runs' 0.666 and 0.899 N·m.

## Why correct the motor targets?

Direct targets met the provisional 0.03 rad mean-error goal but introduced
repeatable phase lag and centimetre-scale drift. We therefore tested two
offline correction passes. Each fits the same signed shoulder-to-wheel
ratio from the teaching trace (about −0.343 rad/rad). For each 100 ms
interval, add 0.85 times this ratio times the preceding replay's mean
wheel error (taught minus reproduced) to the shoulder target. Clip it
to ±0.11 rad. The five other targets keep their recorded future positions.

This is trajectory-specific iterative correction. Each episode needs fresh
replays. It does not establish generalization, the minimum action dimension
or a learned driving policy. The tests guard corrected MAE below 0.004 rad,
peak path offset below 10 mm and absolute lag below 10 ms on these fixtures.

## Local data

Each run writes a compressed NPZ in outputs/teaching, plus one JSON report
per profile. Use --output with src/teaching.py to select another directory.
Each archive has 6,001 states including the terminal observation and 6,000
control intervals. Row i of ctrl and force applies from time[i] to time[i+1].

- time in simulation seconds, full qpos and qvel, arm_q and arm_dq in
  _1 through _6 order (rad and rad/s), angle in rad, gap in metres.
- ctrl and force in actuator order (six SO-101 servos, original four vehicle
  channels, wheel teacher). Teaching archives also store reference in rad.
- The JSON includes per-joint reproduction errors, wheel extrema, path length,
  final XY and limits. Raw episodes stay local. There are no training images,
  MediaPipe inputs, LeRobot conversion, cloud runs or training jobs here.

### Grasp control test

A separate stationary test applied 0.09 N·m for 50 ms with the arm disabled.
Shoulder travel was 0.001486 rad with the grasp and 0.00000020 rad with the
constraint released. The released peg first contacted geometry at 70 ms,
so the comparison stops before contact can also transfer force. The grasp
stays enabled in all full driving trials. Seven tests passed including both
original roadster tests.
