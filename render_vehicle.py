"""Generate review frames from the running local MuJoCo vehicle (requires ffmpeg)."""

from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np

import vehicle


def capture(model, renderer, scenario, seconds, cameras):
    data = mj.MjData(model)
    for _ in range(round(seconds / model.opt.timestep)):
        vehicle.step(model, data, scenario)
    mj.mj_forward(model, data)
    options = mj.MjvOption()
    options.geomgroup[3] = 0  # Hide the duplicate collision meshes.
    for name, azimuth in cameras.items():
        camera = name
        if azimuth is not None:
            camera = mj.MjvCamera()
            mj.mjv_defaultFreeCamera(model, camera)
            camera.distance = 1.56
            camera.azimuth = azimuth
            camera.elevation = -20
            camera.lookat[:] = data.body("chassis").xpos + [0, 0, 0.08]
        renderer.update_scene(data, camera=camera, scene_option=options)
        rgb = renderer.render()
        if np.std(rgb) < 10:
            raise RuntimeError(f"Low contrast or blank {name} frame")
        path = Path("outputs") / f"{name}.jpg"
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "960x600",
                "-i",
                "-",
                "-frames:v",
                "1",
                "-q:v",
                "2",
                str(path),
            ],
            input=rgb.tobytes(),
            check=True,
        )
        print(path)


if __name__ == "__main__":
    model = mj.MjModel.from_xml_path(str(vehicle.build()))
    with mj.Renderer(model, height=600, width=960) as renderer:
        capture(model, renderer, "left", 2.5, {"roadster": 49, "cockpit": None})
        capture(model, renderer, "straight", 4, {"road": None, "rear": 223})
