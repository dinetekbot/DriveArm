# DriveArm with one index finger

> Historical commands for retired experiments use [the original checkout](https://github.com/dinetekbot/DriveArm/tree/3ddc38b). For current commands, see the [launcher guide](../RUNNING.md).

Issue 15 builds on the
[passive teaching mechanism](TEACHING.md). This is a local simulation only.

## Start on the prepared laptop

From the repository root run

```bash
MUJOCO_GL=egl outputs/finger/venv/bin/python src/drive.py --record
```

Omit `--record` to practice without saving. The window opens paused. Click it
so it receives keyboard input. Keep your hand in the camera frame and your
index finger extended upward. The preview acts like a mirror.

1. Point up and press **C** while paused to set neutral. The finger reading
   should be close to zero. Vertical is already the default.
2. Press **Space** with tracking active. Tilt your finger left to turn left,
   right to turn right. Moving an upright hand sideways should leave the
   wheel centered. Try small tilts first. Positive degrees mean left.
3. **Space** pauses simulation time. Press again to resume with valid tracking.
   **R** saves the current episode if recording, resets the car and pauses.
   **Q**, **Esc** or closing the window ends the session and saves if enabled.
4. When tracking is lost, steering briefly holds, then recenters. After
   0.65 s the drive command becomes zero. The simulation lets the vehicle
   slow, then pauses. Point up again and press Space to resume. A disconnected
   camera ends the session. A dashboard pause freezes the vehicle in place.
5. For a clean demonstration avoid pauses and tracking loss. Use short trials
   because the original road scenery has finite length. No lane following,
   automatic recovery or steering assistance is enabled.

| Option | Default | Effect |
|---|---:|---|
| --camera | 0 | Fedora V4L2 index, e.g. 0 for /dev/video0 |
| --speed | 0.45 | Future driving speed in m/s, positive through 0.60. Try `--speed 0.55`. Replay preserves the original schedule. |
| --gain | 0.55 | Requested wheel radians per finger radian outside the dead zone |
| --dead | 3 | Neutral dead zone in degrees |
| --smooth | 0.08 | Exponential filter time constant in seconds, 0 disables smoothing |
| --timeout | 0.65 | Loss duration before propulsion cutoff, 0.3 to 3 s |
| --seconds | 60 | Simulated seconds per attempt, 0.1 to 180 |
| --record | off | Local recording, held in memory until saved |
| --replay PATH | off | Run direct and corrected active reproduction headlessly |

## Install from a clean checkout

Use the [existing Cyberwave arm export](../STORY.md#prepare-the-arm-once) in
outputs/cw7. No Cyberwave key is needed when that export is present. Keep the
GUI environment separate because the SDK environment has headless OpenCV.
Fedora needs a working desktop, Python 3.11, OpenGL/EGL and PortAudio.
The webcam must be enabled and available to the logged-in user. If it
is missing, check the privacy key and `ls /dev/video*`.

```bash
python3.11 -m venv outputs/finger/venv
outputs/finger/venv/bin/python -m pip install --only-binary=:all: -r requirements/requirements-finger.txt
outputs/finger/venv/bin/python -m pip check
curl -fLsS https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task -o outputs/finger/hand_landmarker.task
echo 'fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1  outputs/finger/hand_landmarker.task' | sha256sum -c -
outputs/finger/venv/bin/python -m unittest -v tests.test_drive tests.test_teaching tests.test_vehicle
```

## Reproduce a recording

Use the exact path printed at exit. For the newest original drive in this checkout

```bash
episode=$(ls -t outputs/finger/drive-[0-9]*[0-9].npz | head -1)
outputs/finger/venv/bin/python src/drive.py --replay "$episode"
```

The command simulates fresh direct and corrected SO-101 runs and writes
.direct.npz, .corrected.npz and a metrics JSON alongside the original.
It preserves the recorded propulsion schedule, including stops. All six
targets initially follow the next measured poses. Two offline corrections
adjust only the shoulder. The teaching motor is disabled in both replays.

## Recording contract

Load the original NPZ with NumPy and allow_pickle=False. For observation i,
j = obs_index[i] is the pre-action physics row. Each road image is RGB uint8
200 × 320 × 3 at 10 Hz of simulation time. Webcam imagery and landmarks are
used in memory only. No network upload, training or dataset conversion occurs.

- At 10 Hz, rgb, requested (filtered rad), finger_rad (raw mirrored inclination
  in rad, NaN when invalid), neutral, valid, stopped, wall and input_age.
  Wall time is relative to the first observation and includes manual pauses.
  Age runs from camera read completion to use, excluding hardware latency.
- At 500 Hz, time, qpos, qvel, arm_q, arm_dq, angle, gap and speed include
  the terminal state. The first three qpos columns are chassis XYZ metres,
  the next four are the orientation quaternion in wxyz order. Speed is the
  norm of horizontal velocity in m/s. Arm columns are _1 through _6 in rad
  and rad/s. Angle is the measured handwheel rotation in rad.
- For each 2 ms interval, reference is the interpolated wheel input, propulsion
  is the commanded forward speed, ctrl and force contain all actuator channels.
  The final state has no outgoing action. Finger measurements are teaching
  metadata, excluded from the road image and active replay inputs.

## Engineering notes

The [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/python)
runs on CPU in VIDEO mode in a background thread. The signed angle uses
landmarks 5 and 8 in mirrored pixel coordinates. Short or downward projections
are rejected. This estimates projected orientation, not depth. The latest
sample expires after 250 ms. A 150 ms grace period precedes recentering.
The request is bounded to ±0.30 rad and rate-limited to 1 rad/s. PR #14's
wheel controller remains capped at ±0.45 N·m. The speed ramps from rest to
0.45 m/s in 0.5 s. All six SO-101 servos are disabled and checked for zero
force. Measured steering alone determines wheel geometry through vehicle.drive.

To inspect the taught and reproduced cockpit views side by side, use FFmpeg
with libx264 and the episode variable from above.

```bash
MUJOCO_GL=egl outputs/finger/venv/bin/python render_teaching.py --episode "$episode" --output outputs/finger/human-replay.mp4
xdg-open outputs/finger/human-replay.mp4
```

### Live validation on the Fedora laptop

One 15 s webcam-driven session captured 150 valid observations and 7,501
physics states including the endpoint. No webcam frames were archived.
The 149 wall intervals averaged 10.00 Hz with median/p95 100.1/108.9 ms.
Camera sample age at use was 84.4/126.3 ms median/p95, excluding sensor
latency. The median speed after the first second was 0.44945 m/s. Measured
wheel angle ranged from −0.307 to +0.192 rad. Maximum teaching torque was
0.2335 N·m. All six arm actuator forces stayed zero.

| Replay | Wheel MAE / peak (rad) | Best lag | Peak / final XY error (mm) |
|---|---:|---:|---:|
| Direct | 0.00868 / 0.07025 | 68 ms | 44.29 / 43.83 |
| Corrected | 0.00251 / 0.02139 | 4 ms | 3.12 / 1.38 |

Peak grasp separation was 0.00851 mm in teaching and 0.01156 mm across
both reproductions. No joint limits were exceeded. The teaching motor
produced zero torque in active runs. Corrected playback increased peak
arm torque from 1.92 to 2.40 N·m. Lag is the best alignment to the measured
wheel trace, not end-to-end gesture latency.

This is one successful short drive. Tracking loss and restart were exercised
with synthetic inputs in the offline tests. The human drive contained no
invalid samples. The 10 Hz observation schedule is fixed in simulation time.
Actual display cadence depends on the machine. No action dimension or
learning architecture has been selected.
