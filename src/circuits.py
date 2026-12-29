"""Closed right-lane courses. Geometry and MJCF only, independent of the policy."""
import hashlib
import json
import math
from pathlib import Path
from xml.etree.ElementTree import SubElement

import numpy as np

from bodywork import box
from roads import Road
from steering import xyz
from vehicle import BASE, TRACK, TIRE

MIN_RADIUS = BASE / math.tan(.36)
KEYS = set("name difficulty lane_m direction offset_m heading_deg speed_mps padding cockpit_px timeout_s curbs repeat segments".split())


def check(ok, message):
    if not ok:
        raise ValueError(message)


def number(x, low, high):
    check(type(x) in (float, int) and low <= x <= high, f"Expected number in [{low}, {high}]")
    return x


def unique(pairs):
    check(len(dict(pairs)) == len(pairs), "Duplicate key")
    return dict(pairs)


def segment(row):
    check(isinstance(row, list) and row, "Expected segment array")
    match row:
        case ["straight", length]:
            k0 = k1 = 0
        case ["arc", radius, degrees]:
            number(radius, MIN_RADIUS, 100)
            number(degrees, -360, 360)
            k0 = k1 = math.copysign(1 / radius, degrees)
            length = radius * abs(math.radians(degrees))
        case ["transition", length, k0, k1]:
            for k in (k0, k1):
                number(k, -1 / MIN_RADIUS, 1 / MIN_RADIUS)
        case _:
            raise ValueError(f"Invalid segment {row}")
    number(length, .1, 150)
    n = math.ceil(length / .1)
    return np.full(n, length / n), np.linspace(k0, k1, 2*n+1)[1::2], (k0, k1)


class Circuit(Road):
    def __init__(self, path, *, wide=False):
        raw = Path(path).read_bytes()
        self.digest = hashlib.sha256(raw).hexdigest()
        c = self.config = json.loads(raw, object_pairs_hook=unique)
        check(isinstance(c, dict) and set(c) == KEYS, "Missing or extra configuration keys")
        for key in ("name", "difficulty"):
            check(isinstance(c[key], str) and c[key].strip() and len(c[key]) <= 24, key)
        self.width = w = number(c["lane_m"], 1.52, 2.4 if wide else 1.92) / 2
        self.speed = number(c["speed_mps"], .25, .75)
        number(c["padding"], 1.08, 1.5)
        number(c["cockpit_px"], 160, 320)
        number(c["offset_m"], -.4, .4)
        number(c["heading_deg"], -15, 15)
        number(c["timeout_s"], 10, 900)
        check(type(c["curbs"]) is bool and type(c["cockpit_px"]) is int, "Bad display options")
        check(c["direction"] in ("forward", "reverse"), "Bad direction")
        check(type(c["repeat"]) is int and 1 <= c["repeat"] <= 8, "Bad repeat")
        rows = c["segments"]
        check(isinstance(rows, list) and 1 <= len(rows) <= 100, "Expected 1-100 segments")
        parts = [segment(row) for row in rows] * c["repeat"]
        check(15 <= sum(p[0].sum() for p in parts) <= 180, "Length outside 15-180 m")
        ds, k = (np.concatenate([part[i] for part in parts]) for i in (0,1))
        extremes = np.array([p[2] for p in parts])
        if c["direction"] == "reverse":
            ds, k, extremes = ds[::-1], -k[::-1], -extremes
        self.radius = 1 / max(1e-12, abs(extremes).max())
        check(math.atan(BASE/(self.radius-TRACK/2)) <= .5, "Inner front servo limit")
        # Bound the outer tire sweep with the rear axle following the lane center.
        reach = math.hypot(self.radius+TRACK/2, BASE)+math.hypot(TIRE,.038)
        check(reach-self.radius < w, "Tire envelope too wide for bend")
        check(extremes.max() * (3*w+.16) < .97, "Inner pavement folds")
        check(self.speed*(1+TRACK/(2*self.radius))/TIRE <= 8, "Wheel speed limit")
        # Midpoint integration of tangent heading. No automatic gap-closing segment.
        self.arc = np.r_[0., ds.cumsum()]
        self.length = self.arc[-1]
        check(c["timeout_s"] > self.length/self.speed, "Timeout too short")
        self.yaw = np.r_[0., (ds*k).cumsum()]
        mid = (self.yaw[:-1]+self.yaw[1:])/2
        self.center = np.vstack(([0., 0.], np.cumsum(ds[:, None]*np.c_[np.sin(mid), -np.cos(mid)], axis=0)))
        check(abs(abs(self.yaw[-1])-2*math.pi) < 1e-6 and np.linalg.norm(self.center[-1]) < .002,
              "Open, discontinuous or multiply wound circuit")
        self.center[-1] = 0
        self.left = np.c_[np.cos(self.yaw), np.sin(self.yaw)]
        self.forward = np.c_[self.left[:, 1], -self.left[:, 0]]
        # Equal-width pavement around the divider. Exclude local neighbours by
        # divider arclength, then reject nonlocal overlaps with sampling margin.
        self.divider = self.center+w*self.left
        a = np.r_[0., np.linalg.norm(np.diff(self.divider, axis=0), axis=1).cumsum()]
        r = 2*w+.16
        for i, p in enumerate(self.divider[:-1]):
            delta = a[i:]-a[i]
            mask = np.minimum(delta, a[-1]-delta) > math.pi*r
            check(not np.any(((self.divider[i:][mask]-p)**2).sum(1) < (2*r+.15)**2),
                  "Road overlaps or insufficient clearance")
        check(w > abs(c["offset_m"])+TRACK/2+.038+(BASE/2+TIRE)*abs(math.sin(math.radians(c["heading_deg"])))+.08,
              "Insufficient spawn clearance")
        self.origin = (self.divider.min(0)+self.divider.max(0))/2
        self.span = (np.ptp(self.divider, axis=0).max()+2*r)*c["padding"]

    def draw(self, world):
        w = self.width
        box(world, "grass", (*self.origin, -.006), (self.span, self.span, .0062))
        SubElement(world, "camera", name="overhead", pos=xyz([*self.origin, self.span/2]), fovy="90")
        for i in range(0, len(self.arc)-1, 2):
            j = min(i+2, len(self.arc)-1)
            yaw = (self.yaw[i]+self.yaw[j])/2
            normal = np.array([math.cos(yaw), math.sin(yaw)])
            p = (self.center[i]+self.center[j])/2
            def stripe(offset, width, material, z):
                half = (self.arc[j]-self.arc[i] - offset*(self.yaw[j]-self.yaw[i]))/2
                if material == "asphalt":
                    half += width*abs(self.yaw[j]-self.yaw[i])/2
                box(world, material, (*(p+offset*normal),z), (width, half+.013,.0003),
                    euler=xyz([0,0,yaw]))
            stripe(w, 2*w+.14, "asphalt", .0007)
            if self.arc[i] % 1.2 < .6:
                stripe(w,.014,"line",.0016)
            for sign in (-1,1):
                edge = w+sign*2*w
                stripe(edge,.022,"line",.0016)
                if self.config["curbs"]:
                    stripe(edge+sign*.085,.05,"red" if int(self.arc[i]/.4)%2 else "line",.0017)
        for i in range(20):
            for j in range(2):
                box(world,"line" if (i+j)%2 else "asphalt",
                    (-w+(i+.5)*w/5,(j-.5)*.16,.0026),(w/10,.08,.0003))
