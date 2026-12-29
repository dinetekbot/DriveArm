# Human driving courses · Issue 19

> Historical commands for retired experiments use [the original checkout](https://github.com/dinetekbot/DriveArm/tree/3ddc38b). For current commands, see the [launcher guide](../RUNNING.md).

![Seed 0 training roads through the road camera. Straight and left above, right and S below.](../../docs/roadster/right-lanes.jpg)

## Collect a drive

Use the existing [finger setup](FINGER.md) and [learning environment](LEARNING.md).
Enable the webcam. Start with a training course.

```bash
MUJOCO_GL=egl outputs/finger/venv/bin/python src/drive.py --road straight --seed 0 --split train --record
```

Press C with the index finger upright, then Space. Drive down the middle of the right lane. Keep the dashed divider on your
left and the solid edge on your right. Aim for the transverse finish stripe. The chassis center must cross it. Practice
without `--record`. Omit `--road` for the original environment.

| Key | Effect |
|---|---|
| Space | Drive or pause |
| R | Save the attempt and reset on the same layout |
| 1 / 2 / 3 / 4 | Straight / left / right / S, same seed |
| N | Next seed, wrapping after 99 |
| Q or Esc | Save and close |

Changing roads also closes the current attempt and reopens the camera.
Recalibrate with C. At the finish, wait for active replay to complete.
The window briefly pauses and displays acceptance or rejection after reset.
Press Space to repeat or select another road. Interrupted attempts remain
local for diagnosis. See outputs/courses/drive-*.quality.json for details.

Try seeds 0–2 on each training road with two independent passes. Keep
0.45 m/s for a first collection. An optional `--speed 0.55` changes cruise
speed. Keep speed fixed for comparisons since the policy does not observe it.
Launch a separate session for held-out drives.

```bash
MUJOCO_GL=egl outputs/finger/venv/bin/python src/drive.py --road left --seed 0 --split eval --record
export HF_HOME=$PWD/outputs/hf-cache MUJOCO_GL=egl
outputs/learning-env/bin/python src/collect.py --output outputs/lerobot/courses-v1
outputs/learning-env/bin/python -m unittest -v tests.test_courses tests.test_human_dataset tests.test_drive tests.test_teaching tests.test_vehicle
```

Choose a new output directory per export. By default both splits need accepted runs. For an initial training set only, use `src/collect.py --train-only --output outputs/lerobot/right-v2-01`. This skips evaluation drives and preserves their split assignment.
The exporter independently repeats replay and writes two LeRobot v3 roots
with separate statistics. Use only train for model fitting, normalization
and calibration choices. Reserve eval for final comparisons. The manifest
maps geometry IDs to source hashes, episode indices and replay results.
The same road at another speed remains in its original split. Duplicated
physical trajectories and conflicting layout tags fail validation. Eval
commands are offline references only. Never supply them to a driving policy.

## Right-hand traffic and old drives

The car starts at the right lane center. The original path now describes
this lane throughout the bends. At half-width w, the right edge is at −w,
the divider at +w and the far edge at +3w along the local left normal.
Both lanes are 2w wide. The 8 m stripe spans only the right lane, perpendicular
to its direction. The opposing lane has no traffic. No driving assistance
or change to the vehicle, steering coupling or speed is involved.

New raw recordings carry the traffic version right-v2. Unversioned courses
restore the original single-v1 layout and camera markings for replay.
The new exporter lists them separately as incompatible and preserves
their existing quality reports. Their images show the dashed line in the
old position. Recollect on the new roads for the right-hand policy, even
for drives that passed the original checks. The original six motor labels,
10 Hz observation contract and train/eval seed assignment are unchanged.

To diagnose old or new recordings without writing sidecars, pass one or
more raw NPZ paths to the inspection command.

```bash
outputs/finger/venv/bin/python src/collect.py --inspect outputs/courses/drive-*.npz
```

The inspector skips direct and corrected replay sidecars. Each stage reports center mean absolute and peak error,
finish progress and four tire clearances. fl/fr mean front left/right
and rl/rr mean rear left/right. Negative clearance means outside.
first_s is the first sampled boundary contact or crossing in simulation
seconds. For legacy drives legacy_first_s reproduces the earlier 50 Hz
distance to the closest 10 cm grid point, which includes a small longitudinal
component. New admission measures perpendicular distance to the nearest
lane segment every 2 ms. The clearance criterion still refers to projected
tire centers, not the full rubber width.

## Geometry and admission

The generator adapts the centerline integration from the local feature/visual-expert branch.
Each 8 m course has a straight approach and runout. Bends ramp into and out
of curvature. S roads reverse curvature. Peak curvature ≤0.235 per metre
requires about 0.198 rad by the bicycle model, inside the 0.30 rad input cap.
The same four contact tires and ground plane carry the car. Paint, asphalt
and curbs are visual. No invisible force keeps the car on course.

Disjoint seed streams vary approach, bend length, curvature and S direction.
Half-widths range from 0.760 to 0.959 m, shuffled without replacement across
splits for each family. Straight layouts differ only by width. Nearly identical
straights can occur, so report bend performance separately. All 800 layout
hashes were unique. The hash covers sampled geometry independently of tags.

Each observation pairs the road RGB and measured six-joint pose with six
calibrated motor positions for the following 100 ms. No route metadata,
finger or vehicle state enters the policy. Replay uses the recorded speed
and float32 labels with teaching torque disabled. The initial admission
thresholds below are engineering choices for review.

- Full valid tracking, complete timing, passive arm and intact grasp.
- All four tire centers between the divider and right edge at 500 Hz during teaching and
  active replay. Replay must reach at least 7.95 m along the course.
- Wheel mean absolute error ≤0.010 rad, peak position error ≤50 mm,
  grasp gap below 1 mm, zero limit violations and finite peak arm torque.
  Torque is reported for review. There is no additional arbitrary torque cap.
- Read back every accepted frame, episode boundary and timestamp. Compare
  images, states and the exact hash of physically replayed targets.

## Evidence

Tests cover the right-lane spawn, curve offsets, divider, finish stripe, both boundaries, replay admission, legacy isolation and grouped export.

Open-loop mechanical feasibility tests at 0.45 m/s on training seed 0 used
prescribed wheel references in memory. They produced no training examples.

| Bend | Corrected wheel MAE (rad) | Peak XY error (mm) | Peak arm torque (Nm) |
|---|---:|---:|---:|
| Left | 0.000367 | 8.45 | 0.435 |
| Right | 0.000402 | 8.70 | 0.473 |
| S | 0.000367 | 2.62 | 0.386 |

All crossed the finish and stayed within the lane. Three temporary straight
fixtures exercised 468 frames across two split roots and two layout groups.
The camera views were rendered in MuJoCo. The selector was tested with mock
input. The host had no webcam device for a new human run.

## Free GPU measurement

The laptop exposed zero CUDA devices. Run the prepared private notebook
only on a no-charge runtime. [Colab GPU availability varies](https://research.google.com/colaboratory/faq.html).
The embedded sample path passed a local CPU smoke test with the real checkpoint.
No GPU result or live deployment claim is available yet.

1. Generate with `outputs/learning-env/bin/python colab_benchmark.py` after
   the original #17 export. The prepared file is outputs/DriveArm-GPU.ipynb.
2. In [Colab](https://colab.research.google.com/) choose File → Upload notebook.
   Uploading shares ten original simulated road views, joint poses, the fixed
   task, normalization statistics and benchmark code with Google. Keep private.
   No webcam frames, credentials, raw actions or vehicle states are included.
3. Under Runtime → Change runtime type select a free GPU if offered. Stop if
   unavailable or payment is required. Run all cells in a fresh runtime.
   Download smolvla-4cuda.json and disconnect and delete the runtime.
4. Inspect GPU type, cold time, median, sample p95, 100 ms misses and peak
   PyTorch allocated and reserved MiB. These exclude other GPU processes.
   Ten fresh FP32 predictions follow one cold run. Timings include tokenization,
   transfers, synchronization and denormalization. Each output is 50 × 6.
   Queued actions cannot substitute for fresh camera feedback.

Colab is an inference test environment. Remote network delay and rendering
are outside this measurement. Require end-to-end p95 within 100 ms before
recommending a remote 10 Hz controller. No paid run is proposed.

## Cyberwave demonstration plan

Keep the exported Cyberwave SO-101 asset and the existing local physical
constraints. Local generation gives frame-exact seeded layouts and tire checks
without provisioning 800 Studio scenes. Reuse the [verified external simulation
bridge](CYBERWAVE_INTEGRATION.md)
in a separately approved presentation session. Select one held-out layout,
show the full roadster locally, publish measured simulated joints and velocities
to the existing SO-101 twin and route the synchronized road camera through
the SDK under one session ID. Compare timestamps with a second SDK subscriber.
Display Studio arm motion beside the SDK camera viewer and replay metrics.
The current twin has no verified Studio camera tile or full roadster scene.
Do not claim Studio renders the vehicle or start hosted physics. No changes
to Cyberwave resources or controls were made for these tests.
