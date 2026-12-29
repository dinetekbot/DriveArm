"""Local SO-101 roadster. Vehicle forward is -Y, left is +X, up is +Z."""

from math import atan, tan
from xml.etree.ElementTree import SubElement as add
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

import steering
import bodywork
from steering import RADIUS, xyz

# Longitudinal separation from the mount center to the home peg is 350 mm.
# Leave 44 mm for the dash plus two wheel radii beyond each end.
REACH = 0.350
TIRE = RADIUS
TRACK = 5 * TIRE
BASE = REACH + 0.044 + 4 * TIRE
DECK = 0.14
CORNERS = {"fl": (1, -1), "fr": (-1, -1), "rl": (1, 1), "rr": (-1, 1)}


def running_gear(car, actuators):
    wheels = {}
    for name, (side, end) in CORNERS.items():
        anchor = add(
            car,
            "body",
            name="hub_" + name,
            pos=xyz([side * TRACK / 2, end * BASE / 2, TIRE - DECK]),
        )
        if end < 0:
            add(anchor, "inertial", mass=".12", pos="0 0 0", diaginertia=".0003 .0003 .0003")
            add(
                anchor,
                "joint",
                name="yaw_" + name,
                axis="0 0 1",
                damping=".25",
                range="-.55 .55",
                limited="true",
            )
            add(
                actuators,
                "position",
                name="turn_" + name,
                joint="yaw_" + name,
                kp="45",
                kv="1.5",
                ctrlrange="-.5 .5",
                forcerange="-4 4",
            )
        tire = add(anchor, "body", name="tire_" + name)
        wheels[name] = tire
        add(tire, "joint", name="spin_" + name, axis="1 0 0", damping=".002")
        add(
            tire,
            "geom",
            name="rubber_" + name,
            type="cylinder",
            size=f"{TIRE} .038",
            quat="1 0 1 0",
            mass=".55",
            rgba=".035 .042 .05 1",
            friction="1.2 .002 .0001",
            solref=".008 1",
            priority="2",
        )
        if end > 0:
            add(
                actuators,
                "velocity",
                name="drive_" + name,
                joint="spin_" + name,
                kv="4",
                ctrlrange="-8 8",
                forcerange="-2 2",
            )
    return wheels


def build():
    fixture = steering.build()
    tree = ET.parse(fixture)
    root = tree.getroot()
    root.set("model", "DriveArm Roadster")
    # Use standard compliant contacts. The fixture's extra no-slip solver
    # induced excess chassis creep during stationary tire scrub.
    root.find("option").set("noslip_iterations", "0")
    world = root.find("worldbody")
    car = add(world, "body", name="chassis", pos=xyz([0, 0, DECK + 0.001]))
    add(car, "freejoint", name="vehicle")
    add(
        car,
        "geom",
        type="box",
        size=".19 .53 .025",
        pos="0 0 -.025",
        mass="14",
        rgba=".05 .09 .11 1",
    )
    # Rigidly transfer the complete fixture, including both equality sites.
    for part in list(world):
        if part == car or part.tag not in ("geom", "body"):
            continue
        if part.get("name") == "cyberwave_ground_plane":
            continue
        world.remove(part)
        part.set("pos", xyz(np.fromstring(part.get("pos"), sep=" ") + [-0.0206153, 0.24, 0]))
        car.append(part)
    wheel = car.find("body[@name='wheel']")
    peg_y = float(wheel.get("pos").split()[1]) + 0.062
    mount_y = float(car.find("geom[@name='mount']").get("pos").split()[1])
    if abs(mount_y - peg_y - REACH) > 0.001:
        raise ValueError("Recheck the exported arm reach before fitting the cockpit")
    wheels = running_gear(car, root.find("actuator"))
    bodywork.style(root, car, wheels, BASE, TRACK, TIRE, DECK)
    bodywork.trackside(world)
    add(car, "camera", name="road", pos="0 -.32 .28", xyaxes="-1 0 0 0 -.21 1", fovy="64")
    add(
        car,
        "camera",
        name="cockpit",
        pos="-.38 .247 .48",
        xyaxes="-.66 -.75 0 .53 -.46 1",
        fovy="53",
    )
    root.find("visual/headlight").attrib.update(ambient=".46 .46 .46", diffuse=".44 .44 .44")
    add(
        world,
        "light",
        pos="-1 -.5 2",
        dir=".45 .2 -1",
        type="directional",
        castshadow="false",
        diffuse=".25 .25 .25",
        specular=".65 .65 .65",
    )
    root.find("statistic").attrib.update(center="0 0 .2", extent="1.4")
    root.find("visual/global").attrib.update(azimuth="52", elevation="-20")
    path = fixture.with_name("roadster.xml")
    ET.indent(tree)
    tree.write(path, encoding="utf-8")
    return path


def drive(data, shoulder, speed):
    """Only the physical handwheel sensor determines curvature."""
    data.ctrl[0] = shoulder  # #7 fixture actuator order, checked by steering.py
    angle = float(data.sensor("angle").data[0])
    # Ackermann angles and rear speed split share the same turn center.
    curvature = tan(float(np.clip(angle, -0.36, 0.36))) / BASE
    for side, label in ((1, "l"), (-1, "r")):
        ratio = 1 - side * TRACK / 2 * curvature
        data.actuator("turn_f" + label).ctrl[0] = atan(BASE * curvature / ratio)
        data.actuator("drive_r" + label).ctrl[0] = speed * ratio / TIRE


def step(model, data, scenario):
    # Settle and steer first. Ramp rear-wheel linear speed for half a second.
    target = {"stationary": -0.09, "straight": 0, "left": -0.09, "right": 0.09}[scenario]
    shoulder = target * min(data.time, 1)
    speed = 0 if scenario == "stationary" else 0.45 * min(max(2 * (data.time - 1.5), 0), 1)
    drive(data, shoulder, speed)
    mj.mj_step(model, data)


def viewer(model, scenario, camera):
    import time
    from mujoco import viewer

    data = mj.MjData(model)
    with viewer.launch_passive(model, data) as window:
        window.opt.geomgroup[3] = 0
        if camera == "external":
            window.cam.distance = 1.76
            window.cam.azimuth = 52
            window.cam.elevation = -22
        else:
            window.cam.type = mj.mjtCamera.mjCAMERA_FIXED
            window.cam.fixedcamid = model.camera(camera).id
        start = time.monotonic()
        for i in range(round(6 / model.opt.timestep)):
            step(model, data, scenario)
            if i % 10 == 0:
                if not window.is_running():
                    break
                if camera == "external":
                    with window.lock():
                        window.cam.lookat[:] = data.body("chassis").xpos + [0, 0, 0.08]
                window.sync()
                time.sleep(max(0, start + data.time - time.monotonic()))
    time.sleep(0.5)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument(
        "--scenario", choices=["straight", "stationary", "left", "right"], default="left"
    )
    parser.add_argument("--camera", choices=["external", "road", "cockpit"], default="external")
    args = parser.parse_args()
    path = build()
    model = mj.MjModel.from_xml_path(str(path))
    print(f"Loaded {path} | {model.nv} DOF | {model.nu} actuators")
    if args.viewer:
        viewer(model, args.scenario, args.camera)
