"""Check free fall and floor contact, optionally replaying in the viewer."""

import argparse
import time

import mujoco

MJCF = """
<mujoco model="Falling ball">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <light pos="0 0 3"/>
    <geom type="plane" size="2 2 0.1" rgba="0.4 0.5 0.6 1"/>
    <body pos="0 0 1">
      <freejoint/>
      <geom type="sphere" size="0.1" rgba="1 0.4 0.1 1"/>
    </body>
  </worldbody>
</mujoco>
"""


def check_physics(model):
    data = mujoco.MjData(model)
    # The free joint starts with x, y, z in qpos and linear velocity in qvel.
    start = data.qpos[2]
    mujoco.mj_step(model, data, nstep=round(0.2 / model.opt.timestep))
    expected = start - 0.5 * 9.81 * data.time**2
    print(f"z(0)={start:.6f} m, z({data.time:.3f})={data.qpos[2]:.6f} m "
          f"(ideal {expected:.6f} m)")
    if not (start > data.qpos[2] and abs(data.qpos[2] - expected) < 0.003):
        raise RuntimeError("Free fall outside 3 mm tolerance")

    mujoco.mj_step(model, data, nstep=round(1.8 / model.opt.timestep))
    z, vz = data.qpos[2], data.qvel[2]
    print(f"t={data.time:.3f} s, z={z:.6f} m, vz={vz:.6f} m/s, contacts={data.ncon}")
    if not (data.ncon and abs(z - 0.1) < 0.001 and abs(vz) < 0.001):
        raise RuntimeError("Ball did not settle on the floor")


def replay(model):
    import mujoco.viewer

    data = mujoco.MjData(model)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        start = time.monotonic()
        while viewer.is_running() and data.time < 6:
            mujoco.mj_step(model, data, nstep=5)
            viewer.sync()
            time.sleep(max(0, start + data.time - time.monotonic()))
    # Let the rendering thread finish before Python shuts down.
    time.sleep(0.5)
    print(f"Viewer replay ended at {data.time:.2f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--viewer", action="store_true", help="show a six-second replay")
    args = parser.parse_args()
    print("MuJoCo", mujoco.__version__)
    model = mujoco.MjModel.from_xml_string(MJCF)
    check_physics(model)
    if args.viewer:
        replay(model)
