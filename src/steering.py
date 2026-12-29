"""Compose and run the local Cyberwave SO-101 steering fixture."""

import argparse
import math
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

SOURCE = Path("outputs/cw7/mujoco_scene.xml")
RADIUS = 0.115
LIMIT = 0.70
ARM = ["_" + str(i) for i in range(1, 7)]


def xyz(point):
    return " ".join(f"{v:.10g}" for v in point)


def build(source=SOURCE):
    """Add the fixture beside the exported XML so mesh paths stay relative."""
    if not source.is_file():
        raise FileNotFoundError(f"Missing {source}. See README for Cyberwave export.")
    tree = ET.parse(source)
    root = tree.getroot()
    world = root.find("worldbody")
    gripper = next(b for b in world.iter("body")
                   if b.get("name", "").split("__")[-1] == "gripper")
    robot = mj.MjModel.from_xml_path(str(source))
    data = mj.MjData(robot)
    mj.mj_forward(robot, data)
    hand = data.body(gripper.get("name"))
    # The peg meets the midpoint between the two jaw pads in the home pose.
    grasp = hand.xpos + [0, -0.0775, 0]
    local = hand.xmat.reshape(3, 3).T @ (grasp - hand.xpos)
    ET.SubElement(gripper, "site", name="hand_site", pos=xyz(local), size=".001")
    center = grasp - [0, .062, RADIUS]
    wheel = ET.SubElement(world, "body", name="wheel", pos=xyz(center))
    ET.SubElement(wheel, "joint", name="steering", type="hinge", axis="0 1 0",
                  limited="true", range=f"{-LIMIT} {LIMIT}", damping=".024")
    dark = ".055 .088 .13 1"
    gold = "1 .44 .06 1"
    steel = ".32 .45 .54 1"

    def bar(body, p, q, radius, color, kind="capsule", **attrs):
        ET.SubElement(body, "geom", type=kind, fromto=xyz(p) + " " + xyz(q),
                      size=str(radius), rgba=color, density="480", **attrs)

    def rim(i):
        angle = math.tau * i / 48
        return [RADIUS * math.sin(angle), 0, RADIUS * math.cos(angle)]

    for i in range(48):
        bar(wheel, rim(i), rim(i+1), .009, gold if i in (0, 47) else dark)
    for i in (10, 24, 38):
        bar(wheel, [0, 0, 0], rim(i), .007, steel)
    bar(wheel, [0, -.015, 0], [0, .015, 0], .023, dark, "cylinder")
    bar(wheel, [0, .015, 0], [0, .017, 0], .013, gold, "cylinder")
    bar(wheel, rim(0), [0, .075, RADIUS], .007, gold, "cylinder", name="grip")
    ET.SubElement(wheel, "site", name="peg_site", pos=xyz([0, .062, RADIUS]), size=".001")

    # The exported base mesh starts 30 mm above the ground.
    ET.SubElement(world, "geom", type="box", name="mount",
                  pos=".0208 -.035 .01504", size=".067 .058 .01504", rgba=steel)
    asset = root.find("asset")
    ET.SubElement(asset, "texture", type="2d", name="tiles", builtin="checker",
                  width="256", height="256", rgb1=".61 .67 .71", rgb2=".57 .63 .68")
    material = asset.find("material[@name='cyberwave_ground_plane_material']")
    material.attrib.update(texture="tiles", texrepeat="4 4", texuniform="true",
                           rgba="1 1 1 1")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "headlight", ambient=".32 .32 .32", diffuse=".48 .48 .48")
    ET.SubElement(visual, "quality", shadowsize="2048")
    ET.SubElement(visual, "global", azimuth="225", elevation="-22",
                  offwidth="960", offheight="720")
    ET.SubElement(root, "statistic", center=".02 -.25 .158", extent=".54")

    # Stationary bearing and bracket sit behind the rotating wheel.
    stand = ET.SubElement(world, "body", name="stand", pos=xyz(center))
    z = -center[2]
    bar(stand, [0, -.065, 0], [0, -.017, 0], .014, steel, "cylinder")
    bar(stand, [0, -.062, z+.016], [0, -.062, 0], .015, dark)
    ET.SubElement(stand, "geom", type="box", pos=xyz([0, -.062, z+.006]),
                  size=".076 .045 .006", rgba=dark)
    eq = ET.SubElement(root, "equality")
    ET.SubElement(eq, "connect", name="grasp", site1="hand_site", site2="peg_site",
                  solref=".006 1")
    ET.SubElement(ET.SubElement(root, "sensor"), "jointpos", name="angle", joint="steering")
    ET.SubElement(world, "light", pos=".4 -.3 .9", dir="-.4 0 -1", diffuse=".38 .38 .38", type="directional")
    path = source.with_name("drivearm.xml")
    ET.indent(tree)
    tree.write(path, encoding="utf-8")
    return path


def check(model):
    if (model.nq, model.nv, model.nu) != (7, 7, 6):
        raise ValueError("Expected six arm joints and one passive hinge")
    shoulder = model.jnt_bodyid[0]
    if model.body_weldid[model.body_parentid[shoulder]] != 0:
        raise ValueError("Expected shoulder on a fixed base")
    for i, name in enumerate(ARM):
        joint = model.joint(i)
        if (not joint.name.endswith(name) or model.actuator_trnid[i, 0] != i
                or model.actuator_trntype[i] != mj.mjtTrn.mjTRN_JOINT
                or joint.type[0] != mj.mjtJoint.mjJNT_HINGE):
            raise ValueError(f"Unexpected arm transmission at {i}")
    hinge = model.joint("steering")
    if hinge.id != 6 or hinge.type[0] != mj.mjtJoint.mjJNT_HINGE:
        raise ValueError("Expected wheel hinge after the arm joints")
    if not hinge.limited[0] or not np.allclose(hinge.range, [-LIMIT, LIMIT]):
        raise ValueError("Invalid steering limits")
    sensor = model.sensor("angle")
    if (model.dof_damping[6] <= 0 or sensor.objid[0] != hinge.id
            or sensor.type[0] != mj.mjtSensor.mjSENS_JOINTPOS):
        raise ValueError("Missing wheel damping or angle sensor")
    if not model.eq_active0[model.equality("grasp").id]:
        raise ValueError("The grasp must start engaged")
    print("Arm joints", ARM, "actuators", model.nu, "passive wheel", hinge.range)


def sweep(model, amplitude=.09, viewer=None, data=None):
    """One 6 s sweep plus a 1 s hold. Only the shoulder servo is commanded."""
    if data is None:
        data = mj.MjData(model)
    dt = model.opt.timestep
    angles = []
    worst_gap = 0.
    start = time.monotonic()
    for i in range(round(7 / dt)):
        data.ctrl[0] = -amplitude * math.sin(math.tau * min(data.time, 6) / 6)
        mj.mj_step(model, data)
        angles.append(float(data.sensor("angle").data[0]))
        gap = np.linalg.norm(data.site("hand_site").xpos - data.site("peg_site").xpos)
        worst_gap = max(worst_gap, gap)
        if viewer and i % 10 == 0:
            if not viewer.is_running():
                return
            viewer.sync()
            time.sleep(max(0, start + data.time - time.monotonic()))
    if not np.isfinite(angles).all() or any(w.number for w in data.warning):
        raise RuntimeError("Invalid simulation state or solver warning")
    print(f"Shoulder amplitude {amplitude:.3f} rad | wheel {min(angles):+.6f} to "
          f"{max(angles):+.6f} rad | final {angles[-1]:+.6f} | "
          f"max grip gap {1000*worst_gap:.4f} mm")
    return np.array(angles), worst_gap


def verify(model):
    idle, _ = sweep(model, amplitude=0)
    driven, gap = sweep(model)
    if np.max(np.abs(idle)) > .01:
        raise RuntimeError("Excessive wheel drift with idle arm")
    if not (-LIMIT <= driven.min() < -.15 and .15 < driven.max() <= LIMIT):
        raise RuntimeError("Expected bounded rotation in both directions")
    if gap > .001 or abs(driven[-1]) > .02:
        raise RuntimeError("Check grasp alignment and return to center")


def preview(model):
    from mujoco import viewer
    data = mj.MjData(model)
    with viewer.launch_passive(model, data) as window:
        window.opt.geomgroup[3] = 0
        sweep(model, viewer=window, data=data)
    time.sleep(.5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--viewer", action="store_true")
    args = parser.parse_args()
    path = build()
    print(path)
    model = mj.MjModel.from_xml_path(str(path))
    check(model)
    verify(model)
    if args.viewer:
        preview(model)
