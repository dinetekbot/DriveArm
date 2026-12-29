"""Shared human demonstration score. Never feeds steering or policy inputs."""
import numpy as np
from teaching import DT


class Recovery:
    def __init__(self, road):
        self.road = road
        c = getattr(road, "case", None)
        offset = abs(getattr(c, "offset", 0))
        heading = abs(getattr(c, "heading", 0))
        self.position_limit = np.clip(offset / 2, .08, .15) if offset else .15
        self.angle_limit = np.clip(heading / 2, 4, 8) if heading else 8
        self.count = 0
        self.streak = [0, 0]
        self.best = [0, 0]
        self.start = [None, None]

    def update(self, q):
        w,x,y,z = q[:,3:7].T
        yaw = np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
        nearest = np.concatenate([((chunk[:,None,:2]-self.road.center)**2).sum(2).argmin(1)
                                  for chunk in np.array_split(q, 1+len(q)//256)])
        angle = np.degrees(yaw - self.road.yaw[nearest])
        angle = (angle + 180) % 360 - 180
        lateral = self.road.lateral(q[:,:2])
        self.position, self.heading = lateral[-1], angle[-1]
        for j,(distance,deg) in enumerate(((self.position_limit,self.angle_limit),(.08,4))):
            ok = (abs(lateral)<=distance) & (abs(angle)<=deg)
            for i, passed in enumerate(ok):
                self.streak[j] = self.streak[j]+1 if passed else 0
                self.best[j] = max(self.best[j], self.streak[j])
                if self.start[j] is None and self.streak[j] >= round(1/DT)+1:
                    self.start[j] = (self.count+i-round(1/DT))*DT
        self.count += len(q)

    def seconds(self, j, best=False):
        return max(0, (self.best if best else self.streak)[j]-1)*DT

    def score(self, metrics, stage):
        metrics.update(recovery_s=self.start[1], human_recovery_s=self.start[0],
                       human_best_s=self.seconds(0, True), precision_best_s=self.seconds(1, True),
                       human_limits=[self.position_limit,self.angle_limit])
        if self.start[0] is None:
            raise ValueError(f"{stage} recovery held {self.seconds(0,True):.2f} of 1.00 s")
