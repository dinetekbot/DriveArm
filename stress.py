"""Split-aware scenario generator. No policy inputs are constructed here."""

from dataclasses import asdict
from stress_suite import Case
import json
import hashlib
import math
from pathlib import Path

import mujoco as mj
import numpy as np

import roads
import teaching as t
from bodywork import box
from steering import xyz
from vehicle import BASE, CORNERS, TIRE, TRACK

OUT = Path("outputs/stress")
NAMES = tuple(CORNERS)


class Course(roads.Road):
    def __init__(self, c, split="eval"):
        c.check()
        super().__init__(c.kind if c.kind in roads.KINDS else "straight", split, c.seed)
        self.case = c
        self.kind = c.kind
        self.finish = c.length
        if c.length != 8 or c.kind not in roads.KINDS:
            self.arc = np.arange(-20, 10 * c.length + 31) / 10
            u = np.maximum(0, self.arc - 1)
            if c.kind == "late":
                u = np.maximum(0, self.arc - (c.length - 6))
            k = np.zeros_like(u)
            if c.kind == "slalom" or c.kind == "s":
                k = c.peak * np.sin(u * 2 * np.pi / (6 + 2 * c.transition))
            elif c.kind != "straight":
                span = 3.5 if c.kind == "weave" else 4.5
                idx = np.floor(u / span).astype(int)
                v = u % span
                ramp = np.minimum(1, np.minimum(v, span - v) / c.transition)
                k = c.peak * ramp * (1 - 2 * (idx % 2)) * np.take([1, 0.80, 0.67, 0.87], idx % 4)
                if c.kind != "weave":
                    k[idx > 0] = 0
                if c.kind == "right":
                    k *= -1
            k[self.arc > c.length] = 0
            self.yaw = np.cumsum(k) * 0.1
            self.left = np.c_[np.cos(self.yaw), np.sin(self.yaw)]
            self.forward = np.c_[np.sin(self.yaw), -np.cos(self.yaw)]
            self.center = np.cumsum(0.1 * self.forward, axis=0) - 0.05 * self.forward
            self.center -= self.center[20].copy()
            self.divider = self.center + self.width * self.left
            geometry = np.c_[self.center, self.yaw, np.full(len(u), self.width)]
            self.id = hashlib.sha256(
                self.traffic.encode() + geometry.round(6).astype("<f8").tobytes()
            ).hexdigest()
        self.curvature = float(abs(np.diff(self.yaw)).max() * 10)
        # The measured handwheel-to-Ackermann linkage retains its original ratio.
        self.max_k = math.tan(0.36) / (BASE * c.wheelbase)
        if self.curvature > self.max_k or np.max(abs(self.yaw)) > 1.48:
            raise ValueError("Course exceeds steering or forward-route envelope")
        if c.speed * (1 + math.tan(0.36) * TRACK / (2 * BASE)) / TIRE > 8:
            raise ValueError("Rear wheel speed outside validated actuator range")

    def metadata(self):
        return dict(super().metadata(), scenario_json=json.dumps(asdict(self.case), sort_keys=True))

    def draw(self, world):
        prior = len(world)
        super().draw(world)
        c = self.case
        for g in list(world)[prior:]:
            if c.length > 30 and g.get("material") == "grass":
                g.set("size", "80 80 .0062")
            if g.get("material") == "line" and float(g.get("size").split()[1]) == 0.045:
                i = 20 + 10 * c.length
                g.set("pos", xyz([*self.center[i], 0.0024]))
                g.set("euler", xyz([0, 0, self.yaw[i]]))
        rng = np.random.default_rng(c.seed)
        for i, (p, left) in enumerate(zip(self.center, self.left)):
            if c.texture:
                for off in rng.uniform(-self.width * 0.94, self.width * 0.94, 3):
                    box(
                        world,
                        "asphalt",
                        (*(p + off * left), 0.0011),
                        (0.022, 0.035, 0.00005),
                        euler=xyz([0, 0, self.yaw[i]]),
                        name=f"fleck_{i}_{off:.10g}",
                    )
            if c.shadows and i % 32 == 4:
                # Static bands of projected shade. Avoid shadow acne on coplanar asphalt strips.
                box(
                    world,
                    "carbon",
                    (*(p + self.width * left), 0.003),
                    (2 * self.width + 0.7, 0.35, 0.0001),
                    euler=xyz([0, 0, self.yaw[i] + 0.20]),
                    name=f"shade_{i}",
                )
            if c.scenery and i % 18 == 0:
                for off in (-self.width - 1.25, 3 * self.width + 1.25):
                    box(world, "trees", (*(p + off * left), 0.46), (0.42, 0.54, 0.46))
        if c.wheelbase != 1:
            car = world.find("body[@name='chassis']")
            for name in NAMES:
                h = car.find("body[@name='hub_" + name + "']")
                pos = np.fromstring(h.get("pos"), sep=" ")
                pos[1] *= c.wheelbase
                h.set("pos", xyz(pos))
            for g in car.findall("geom[@fromto]"):
                v = np.fromstring(g.get("fromto"), sep=" ")
                if np.isclose(abs(v[1]), BASE / 2) and np.isclose(abs(v[4]), BASE / 2):
                    v[[1, 4]] *= c.wheelbase
                    g.set("fromto", xyz(v))


def scene(c, split="eval"):
    road = Course(c, split)
    m = t.build(road)
    m.opt.disableactuator = 1 << t.TEACHER
    m.vis.quality.offsamples = 0
    if c.mass != 1:
        ch = m.body("chassis")
        # Adjust only chassis ballast to change total mass. Keep arm inertias intact.
        old = float(ch.mass[0])
        ch.mass[0] += m.body_mass.sum() * (c.mass - 1)
        ch.inertia[:] *= ch.mass[0] / old
        mj.mj_setConst(m, mj.MjData(m))
    for key in NAMES:
        m.geom("rubber_" + key).friction[0] *= c.friction
    for key in ("turn_fl", "turn_fr"):
        servo = m.actuator(key)
        servo.gainprm[0] *= c.steering
        servo.biasprm[1] *= c.steering
    m.vis.headlight.ambient[:] *= c.light
    m.vis.headlight.diffuse[:] *= c.light
    m.light_diffuse[:] *= c.light
    if c.sun:
        m.light_dir[:] = [math.sin(c.sun), math.cos(c.sun), -1]
        m.light_dir[:] /= np.linalg.norm(m.light_dir, axis=1)[:, None]
    if c.shadows:
        for i in range(m.ngeom):
            if m.geom(i).name.startswith("shade_"):
                m.geom_matid[i] = -1
                m.geom_rgba[i] = [0.04, 0.06, 0.10, 0.42]
    if c.surface:
        m.mat("asphalt").rgba[:3] = [0.38, 0.32, 0.29]
    if c.stripes:
        m.mat("line").rgba[:3] = [1, 0.81, 0.29]
    if c.texture:
        m.geom_matid[[i for i in range(m.ngeom) if m.geom(i).name.startswith("fleck_")]] = -1
        for i in range(m.ngeom):
            if m.geom(i).name.startswith("fleck_"):
                m.geom_rgba[i] = [0.23, 0.25, 0.29, 1]
    d = mj.MjData(m)
    d.qpos[0] = c.offset
    a = math.radians(c.heading) / 2
    d.qpos[3:7] = [math.cos(a), 0, 0, math.sin(a)]
    mj.mj_forward(m, d)
    if (
        d.ncon
        or np.linalg.norm(d.site("hand_site").xpos - d.site("peg_site").xpos) > 0.001
        or np.min(clearance(road, m, d)[1]) <= 0
    ):
        raise ValueError("Invalid or out-of-lane initial state")
    return road, m, d


def clearance(road, m, d):
    """Projected oriented tire envelopes. Conservative rectangle, not contact pressure."""
    points = []
    for k in NAMES:
        g = d.geom("rubber_" + k)
        axis = g.xmat.reshape(3, 3)[:2, 2]
        roll = np.array([axis[1], -axis[0]])
        points.extend(
            [g.xpos[:2] + s * 0.038 * axis + e * TIRE * roll for s in (-1, 1) for e in (-1, 1)]
        )
    lateral = road.lateral(np.array(points)).reshape(4, 4)
    return lateral, road.width - np.max(abs(lateral), axis=1)


def camera(rgb, c):
    if c.contrast == 1 and c.brightness == 0:
        return rgb
    return np.clip((rgb.astype(float) - 128) * c.contrast + 128 + c.brightness, 0, 255).astype(
        np.uint8
    )
