# DriveArm

[First SmolVLA training notebook and paused deployment](TRAINING.md)

[Seeded human driving courses, replay checks and GPU notebook](COURSES.md)

[Human LeRobot v3 dataset and SmolVLA CPU benchmark](LEARNING.md)

[Drive with one index finger — setup, controls and recording](FINGER.md)

[Passive teaching and active reproduction — video, results and commands](TEACHING.md)

## Local SO-101 roadster (issue #9)

![DriveArm during a left turn](docs/roadster/roadster.jpg)

| Cockpit at 2.5 s | Road at 4 s | Rear view |
|---|---|---|
| ![Arm reaching the wheel](docs/roadster/cockpit.jpg) | ![Road camera](docs/roadster/road.jpg) | ![Rear bodywork](docs/roadster/rear.jpg) |

### Run it

Use the Python environment below. For a new clone, first [prepare the arm](#prepare-the-arm-once)
using an existing export ZIP or an authorized Cyberwave download. The local
bundle already contains the export. All vehicle commands run offline.

```bash
source .venv/bin/activate
python vehicle.py
python vehicle.py --viewer --scenario left
python vehicle.py --viewer --scenario right --camera cockpit
python vehicle.py --viewer --scenario straight --camera road
python vehicle.py --viewer --scenario stationary
python -m unittest -v test_vehicle
python steering.py
python falling_ball.py
```

The builder writes `outputs/cw7/roadster.xml` alongside the meshes.
Loading that XML alone shows a vehicle at rest. The six-second Python
replay supplies the shoulder and speed commands and closes automatically.
To regenerate the four review frames on Fedora with EGL and FFmpeg, run
`MUJOCO_GL=egl python render_vehicle.py`. JPEGs go to `outputs/`.

### How steering and propulsion work

The existing gripper constraint transfers force to the passive wheel.
The controller reads the wheel's joint-position sensor each step. Only
that measurement sets curvature. The arm command has no direct path to
the knuckle servos. The two front wheels roll freely, and the rear axle
uses two torque-limited velocity servos. No code moves the chassis by
writing its position.

- The 350 mm mount-to-peg reach plus 44 mm dash allowance and four
  115 mm radii give an 854 mm wheelbase. The track is five radii
  (575 mm). The builder checks the original reach within 1 mm.
- The chassis has a six-DOF free joint. The arm, plate, wheel bearing
  and cameras travel with it. Four tires contact the exported ground plane.
  The vehicle uses standard MuJoCo friction without the bench fixture's
  extra no-slip iterations to limit creep during stationary steering.
- The sensor angle is clipped to ±0.36 rad for the mapping. With wheelbase
  L and track T, curvature k = tan(angle) / L. For side s (+1 left, −1 right)
  the wheel path factor is f = 1 − sTk/2. Front servo targets are
  atan(Lk/f), and rear spin targets are speed × f / tire radius.
  This Ackermann approximation gives the inside front wheel a larger turn
  and the inside rear wheel a lower speed. Actual tire angles can differ
  from the targets under load.
- Each run begins at rest. The shoulder ramps to ±0.09 rad over one
  second, or stays at zero for straight travel. Moving trials start
  propulsion at 1.5 s and reach the 0.45 m/s target at 2 s.

### Measured results

MuJoCo 4.1.0, 2 ms steps, independent six-second runs. Coordinates use
+X left and −Y forward at launch. Angles are radians. Speed is mean
planar chassis speed over the last three seconds.

| Run | Wheel | Front L / R | Final X / Y (m) | Yaw | Speed (m/s) |
|---|---:|---:|---:|---:|---:|
| Stationary | +0.26316 | +0.28785 / +0.24202 | −0.0002 / +0.0012 | −0.0010 | 0.0000 |
| Straight | −0.00001 | 0 / 0 | 0 / −1.8988 | 0 | 0.4494 |
| Left | +0.26295 | +0.25845 / +0.21130 | +0.6954 / −1.7456 | +0.5219 | 0.4501 |
| Right | −0.26271 | −0.21111 / −0.25821 | −0.6947 / −1.7459 | −0.5214 | 0.4501 |

All four tires contacted the ground at every 20 ms check after 0.5 s.
Maximum sampled grasp separation was 0.0134 mm. Stationary tire scrub
moved the unfixed chassis about 1.2 mm. Tests also check arm-only input
with a centered wheel, transmission structure, camera attachment, wheel
spin, turn direction, travel, speed and solver warnings.

### Scope and reuse

The SO-101 uses the Cyberwave export described below. The SDK 0.7.6
environment manager supports MuJoCo, URDF and USD export. Its asset APIs
include URDF creation, GLB upload and Cyberwave package import. A round trip
of the assembled MJCF through Studio, including equality constraints and
Python steering logic, remains unverified. No uploads or cloud control
are part of this run.

This is a low-speed test rig. Body panels, gauges, mirrors and scenery
are visual geometry. The chassis has a simplified collision hull, rigid
axles, cylindrical tires and no suspension. The grip is pre-secured. The
road is a straight test strip, and the curved trials are open-loop tests,
without path following or learning.

## MuJoCo smoke test

Tested on Fedora 38 with Python 3.11.8. From the repository root, run

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --no-cache-dir -r requirements.txt
python -m pip check
python falling_ball.py
```

The default test runs on CPU without a window. On a desktop with OpenGL,
run `python falling_ball.py --viewer` to repeat the checks and watch a
six-second replay. Close the window to end the replay early.

## How the test works

[MuJoCo's Python bindings](https://mujoco.readthedocs.io/en/stable/python.html)
compile the inline MJCF (MuJoCo XML) into an `MjModel`, the description of
the scene and physics settings. Each run creates fresh `MjData` for the
changing state, including time, positions (`qpos`) and velocities (`qvel`).

A joint defines how a body can move relative to its parent. The ball's
free joint permits translation and rotation in all three dimensions.
The floor stays fixed to the world. An actuator converts a control input
into force or torque, such as torque at an arm hinge. Gravity alone starts
the ball moving, so this model has no actuators.

Each `mj_step` advances time by one timestep (2 ms here). The `nstep`
argument repeats that operation. The script exits with an error if either
check fails.

- After 100 steps, the center should be within 3 mm of the free-fall
  prediction, 1 − ½ × 9.81 × 0.2² = 0.8038 m. Discrete integration
  introduces a small error.
- After 900 more steps, the sphere should touch the floor (`ncon` counts
  contacts). Its center should be within 1 mm of its 0.1 m radius above
  the floor, with vertical speed below 1 mm/s. MuJoCo's soft contact
  allows slight penetration.

## SO-101 steering fixture (issue #7)

Start in the repository root with the virtual environment above active.
If the export is already present, skip directly to the local run.

### Prepare the arm once

For a trusted ZIP exported from the existing DriveArm environment, run
`python export_arm.py /path/to/mujoco_scene.zip`. This path works offline.

Alternatively, with access to the DriveArm workspace, set
`CYBERWAVE_API_KEY` locally (shell or ignored `.env`) and run

```bash
python -m pip install cyberwave==0.7.6
python export_arm.py
```

The SDK is optional for local physics. The helper uses the existing
environment UUID in `export_arm.py`, skips download when the XML exists,
and never provisions resources or starts a simulator. Keep the key private.
A fresh clone requires either the ZIP or workspace access. Exported assets
and generated scenes stay in ignored `outputs/`.

### Run locally

```bash
python steering.py
python steering.py --viewer
```

Both commands build `outputs/cw7/drivearm.xml` beside the exported
`mujoco_scene.xml` and its `assets/` folder. The first checks mechanics
headlessly. The second adds a seven-second desktop replay. Opening the
generated XML alone loads the fixture with the arm at rest. The Python
loop supplies the shoulder trajectory. No key or network is used by
`steering.py`.

### How steering works

The [Cyberwave SO-101 demo](https://github.com/cyberwave-os/cyberwave-python/tree/main/examples/so101_mujoco_demo)
uses scene export to run MuJoCo locally. We reused that export path
and the existing DriveArm SO-101 model, including its fixed base, mesh
geometry, inertias, collision shapes, six joints and position servos.
The local fixture assumes this export's home pose, axes and jaw geometry.
A changed Studio layout may require recalibration. The tested source XML
had SHA-256 `f3f632c7569ff97a7f8f1ecfaa22e6dfc558ed103d38bf8723fb0302fbdf9010`.

The exported scene lacked a steering mechanism. The builder adds a
115 mm radius rim, an orange grip peg, a support and a passive Y-axis
hinge with ±0.70 rad limits and 0.024 N·m·s/rad damping. A fixed plate
fills the 30 mm gap under the arm.

1. The shoulder servo receives a six-second sinusoidal target with
   amplitude 0.09 rad. All other arm servo targets stay at zero.
2. A MuJoCo `connect` equality keeps a point between the jaws aligned
   with a point on the peg. The solver transmits force while allowing
   relative rotation. This models an already secured grip. Finger closure,
   frictional slip and grasp acquisition are outside this demonstration.
3. The hinge rotates under the resulting torque. It has no actuator.
   A `jointpos` sensor named `angle` measures its rotation in radians.
   The script never writes wheel position or velocity.
4. The arm holds the center target for one second. Damping resists
   motion. The arm and grasp provide the restoring force.

### Acceptance checks

The script checks fixed mounting, arm transmissions, hinge limits,
damping, sensor binding and the active grasp. The idle case must stay
within 0.01 rad. The driven case must pass ±0.15 rad, stay within the
limits, keep the grasp points within 1 mm and finish within 0.02 rad of
center. Solver warnings or nonfinite angles fail the run.

MuJoCo 4.1.0 at 2 ms produced −0.255850 to +0.256106 rad, with a final
angle of −0.006014 rad and maximum site separation of 0.0093 mm.
The idle wheel stayed within 0.000001 rad. The sweep checks the range
during operation without deliberately hitting the end stops.

A later integration can stream measured joint state to Cyberwave as in
the official demo, after verifying the mapping for the added wheel.
This milestone runs entirely locally after export. It does not publish
telemetry or commands, implement a vehicle or train a policy.
