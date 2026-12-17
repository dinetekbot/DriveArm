# DriveArm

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

## Next task

Use TheRobotStudio's [SO-101 MJCF and meshes](https://github.com/TheRobotStudio/SO-ARM100/tree/main/Simulation/SO101)
with the default `so101_new_calib.xml` in `scene.xml`. Joint zero is at
midrange. The legacy calibration uses a horizontally extended pose, so
the same angle commands would describe a different pose.

## Cyberwave SO-101 inspection (issue #5)

Use the same virtual environment and reinstall the pinned requirements
after switching branches. The base [Cyberwave SDK](https://github.com/cyberwave-os/cyberwave-python)
provides scene discovery, robot schemas and simulation telemetry. No
additional simulator, camera or training packages are needed for inspection.

1. Choose the DriveArm workspace in [Cyberwave](https://cyberwave.com/profile).
   Its API key authenticates requests with your workspace permissions.
   Set `CYBERWAVE_API_KEY` in your local environment or put a single
   `CYBERWAVE_API_KEY=...` line in the ignored project `.env`. Keep the
   key out of chat, Git, screenshots and shell history.
2. An **environment** is a scene. A **twin** is one instance of a catalog
   asset in that scene. The script looks for one test scene matching
   the naming rules below. If necessary, set
   `CYBERWAVE_ENVIRONMENT_ID` in the shell to the verified test scene UUID.
3. Run from the repository root with the virtual environment active.

```bash
python -m pip install --no-cache-dir -r requirements.txt
python -m pip check
python -m unittest -v test_inspect_arm
python inspect_arm.py
```

The script verifies simulation mode and the sim state source. It selects
one SO-101 by registry ID and fetches it by existing twin UUID. It creates
nothing, starts no simulator and sends no motion. It prints schema limits
in radians (None means unavailable) and listens for five seconds. Only
measured positions tagged sim with Unix timestamps in seconds during the
sample count. Other clocks, missing timestamps or a stopped simulation
can leave readings unverified. Client mode alone cannot prove the
simulator is running.

[Joint control](https://github.com/cyberwave-os/cyberwave-python/blob/main/examples/joints.py)
and [arm pose](https://github.com/cyberwave-os/cyberwave-python/blob/main/examples/get_pose.py)
use the same joint state. The SDK can update cached positions on publish.
A command or cache read alone cannot verify motion. The
[historical arm example](https://github.com/cyberwave-os/cyberwave-python/blob/7bd43f6d73d388bc8f641681bb29b663b83afbb9/examples/actuate_arm.py)
creates a twin and sweeps a joint. DriveArm needs an existing instance,
owner approval, a bounded move, independent feedback and a verified return.

For the next milestone, the official
[SO-101 MuJoCo demo](https://github.com/cyberwave-os/cyberwave-python/tree/main/examples/so101_mujoco_demo)
exports a Cyberwave scene and universal schema for local physics, then
streams joint state and camera feeds to Studio. Evaluate export from the
existing test scene first. Skip the demo's environment creation step.
The installed MuJoCo exceeds the documented 3.2.5 minimum. Export,
asset calibration and runtime compatibility still need verification.

### Reproducible scene setup

Use Python for discovery and setup. Use Studio to check the selected
workspace, inspect the scene visually and edit placement. Start with
the owner's existing workspace UUID and the credentials described above.

```bash
python -m unittest -v
python setup_scene.py WORKSPACE_UUID
```

The default preview stops at the first missing resource. Only after
confirming the workspace and missing resources, run
`python setup_scene.py WORKSPACE_UUID --apply`. Repeat the preview to
check the returned IDs. Run one setup process at a time.

- The script never creates a workspace. It scopes projects by workspace
  UUID itself because SDK 0.7.6 ignores the project list's workspace filter.
- It checks for an existing test scene before creating a project. Recognized
  names are DriveArm, DriveArm Test, DriveArm Test Environment and DriveArm Test Scene,
  ignoring case, spaces and punctuation. The existing DriveArm scene
  belongs directly to the workspace. It needs no project and is reuse-only.
  Only scenes with the selected workspace UUID are considered. An existing scene in another
  project can be reused with its arm but receives no new twin.
- Missing resources are created in order under explicit parents, using
  DriveArm, DriveArm Test and the catalog asset the-robot-studio/so101.
  Each creation is checked by listing again. A renamed twin is recognized
  by asset identity. Existing transforms and scene edits stay intact.
- Ambiguous matches stop setup. If Studio uses unrelated names or the
  account cannot see all resources, verify IDs before using --apply.
  For read-only inspection of a differently named scene, set
  CYBERWAVE_ENVIRONMENT_ID in the shell and run inspect_arm.py.
- Sequential reuse depends on complete, current SDK listings. There is no
  atomic lock across clients. After an interrupted write, verify in Studio
  and preview again before retrying. No motion or simulation start occurs.
