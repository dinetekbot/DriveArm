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
