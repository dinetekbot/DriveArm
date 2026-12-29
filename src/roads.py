"""Seeded right-hand traffic courses with legacy single-lane replay. Centerline integration adapted from visual-expert/lanes.py."""

import hashlib

import numpy as np

from bodywork import box
from steering import xyz

KINDS = ("straight", "left", "right", "s")
SPLITS = ("train", "eval")
FINISH = 8.0
LEGACY = "single-v1"
TRAFFIC = "right-v2"


class Road:
    def __init__(self, kind, split, seed, traffic=TRAFFIC):
        if traffic not in (TRAFFIC, LEGACY):
            raise ValueError("Unknown traffic configuration")
        self.traffic = traffic
        if kind not in KINDS or split not in SPLITS or not 0 <= seed < 100:
            raise ValueError("Select a road, split and seed from 0 to 99")
        self.kind, self.split, self.seed = kind, split, seed
        # Unique millimetre widths even for straights. Shuffle before assigning splits.
        index = 100 * SPLITS.index(split) + seed
        self.width = (760 + int(np.random.default_rng(19).permutation(200)[index])) / 1000
        rng = np.random.default_rng([19, index, KINDS.index(kind)])
        ds = 0.1
        self.arc = np.arange(-20, 111) * ds
        u = np.maximum(self.arc - rng.uniform(0.7, 1.3), 0)
        length = rng.uniform(5.3, 6.6)
        phase = np.clip(u / length, 0, 1)
        peak = rng.uniform(0.15, 0.235)
        if kind == "s":
            curvature = peak * rng.choice([-1, 1]) * np.sin(2 * np.pi * phase)
        else:
            sign = {"straight": 0, "left": 1, "right": -1}[kind]
            curvature = sign * peak * np.clip(np.minimum(u, length - u), 0, 1)
        self.yaw = np.cumsum(curvature) * ds
        self.left = np.column_stack((np.cos(self.yaw), np.sin(self.yaw)))
        self.forward = np.column_stack((np.sin(self.yaw), -np.cos(self.yaw)))
        step = ds * self.forward
        self.center = np.cumsum(step, axis=0) - step / 2
        self.center -= self.center[20].copy()
        # The reference path is the assigned lane center, including the spawn at arc 0.
        # Positive lateral displacement is to the driver's left.
        self.divider = self.center + self.width * self.left
        geometry = np.column_stack((self.center, self.yaw, np.full(len(self.arc), self.width)))
        prefix = b"" if traffic == LEGACY else traffic.encode()
        self.id = hashlib.sha256(prefix + geometry.round(6).astype("<f8").tobytes()).hexdigest()

    def metadata(self):
        return dict(
            kind=self.kind, split=self.split, seed=self.seed, layout=self.id, traffic=self.traffic
        )

    @classmethod
    def restore(cls, data):
        road = cls(
            str(data["kind"]),
            str(data["split"]),
            int(data["seed"]),
            str(data.get("traffic", LEGACY)),
        )
        if road.id != str(data["layout"]):
            raise ValueError("Road identity mismatch")
        return road

    def locate(self, xy):
        delta = xy - self.center
        i = np.argmin(np.sum(delta**2, axis=1))
        return self.arc[i] + delta[i] @ self.forward[i], delta[i] @ self.left[i]

    def lateral(self, xy):
        """Signed distance to the nearest point on a lane segment, in metres."""
        edge = np.diff(self.center, axis=0)
        norm = (edge**2).sum(axis=1)
        result = np.empty(len(xy))
        for start in range(0, len(xy), 256):
            points = xy[start : start + 256]
            delta = points[:, None, :] - self.center[:-1]
            fraction = np.clip(np.einsum("ijk,jk->ij", delta, edge) / norm, 0, 1)
            residual = delta - fraction[:, :, None] * edge
            dist2 = np.einsum("ijk,ijk->ij", residual, residual)
            idx = dist2.argmin(axis=1)
            rows = np.arange(len(idx))
            sign = np.einsum("ij,ij->i", residual[rows, idx], self.left[idx])
            result[start : start + len(idx)] = np.copysign(np.sqrt(dist2[rows, idx]), sign)
        return result

    def draw(self, world):
        box(world, "grass", (0, 0, -0.006), (40, 40, 0.0062))
        for i, (p, normal, yaw) in enumerate(zip(self.center, self.left, self.yaw)):
            # Keep the fine collision-check grid and draw fewer overlapping strips.
            if i % 2:
                continue

            def strip(offset, mat, z, width, length=0.105):
                box(
                    world,
                    mat,
                    (*(p + offset * normal), z),
                    (width, length, 0.0003),
                    euler=xyz([0, 0, yaw]),
                )

            two = self.traffic == TRAFFIC
            divider = self.width if two else 0
            span = self.width + divider
            # Offset curves stretch on the outside of a bend. Cover the longest edge.
            strip(divider, "asphalt", 0.0007, span + 0.14, 0.18 if two else 0.132)
            if i % 12 < 6:
                strip(divider, "line", 0.0016, 0.014, 0.127 if two else 0.105)
            for side in (-1, 1):
                edge = divider + side * span
                length = 0.175 if two and side == 1 else 0.127
                strip(edge, "line", 0.0016, 0.022, length)
                strip(
                    edge + side * 0.085,
                    "red" if i // 4 % 2 else "line",
                    0.0016,
                    0.05,
                    length,
                )
                if i % 14 == 0:
                    xy = p + (edge + side * 0.32) * normal
                    box(world, "line", (*xy, 0.15), (0.023, 0.023, 0.15))
                    box(world, "amber", (*xy, 0.26), (0.024, 0.024, 0.03))
            if self.arc[i] == FINISH:
                strip(0, "line", 0.0024, self.width, 0.045)
