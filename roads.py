"""Seeded single-lane courses. Centerline integration adapted from visual-expert/lanes.py."""

import hashlib

import numpy as np

from bodywork import box
from steering import xyz

KINDS = ("straight", "left", "right", "s")
SPLITS = ("train", "eval")
FINISH = 8.0


class Road:
    def __init__(self, kind, split, seed):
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
        geometry = np.column_stack((self.center, self.yaw, np.full(len(self.arc), self.width)))
        self.id = hashlib.sha256(geometry.round(6).astype("<f8").tobytes()).hexdigest()

    def metadata(self):
        return dict(kind=self.kind, split=self.split, seed=self.seed, layout=self.id)

    @classmethod
    def restore(cls, data):
        road = cls(str(data["kind"]), str(data["split"]), int(data["seed"]))
        if road.id != str(data["layout"]):
            raise ValueError("Road identity mismatch")
        return road

    def locate(self, xy):
        delta = xy - self.center
        i = np.argmin(np.sum(delta**2, axis=1))
        return self.arc[i] + delta[i] @ self.forward[i], delta[i] @ self.left[i]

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

            strip(0, "asphalt", 0.0007, self.width + 0.14, 0.132)
            if i % 12 < 6:
                strip(0, "line", 0.0016, 0.014)
            for side in (-1, 1):
                strip(side * self.width, "line", 0.0016, 0.022, 0.127)
                strip(
                    side * (self.width + 0.085),
                    "red" if i // 4 % 2 else "line",
                    0.0016,
                    0.05,
                    0.127,
                )
                if i % 14 == 0:
                    xy = p + side * (self.width + 0.32) * normal
                    box(world, "line", (*xy, 0.15), (0.023, 0.023, 0.15))
                    box(world, "amber", (*xy, 0.26), (0.024, 0.024, 0.03))
            if self.arc[i] == FINISH:
                strip(0, "line", 0.0024, self.width, 0.045)
