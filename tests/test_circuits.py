import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from challenge import Lap
from circuits import Circuit


class CircuitTests(unittest.TestCase):
    def test_frozen(self):
        for key in ("easy","normal","hard"):
            p = Path(f"circuits/{key}.json")
            road = Circuit(p)
            self.assertEqual(road.digest,p.with_suffix(".sha256").read_text().strip())
            self.assertAlmostEqual(np.linalg.norm(road.center[-1]),0)

    def test_invalid(self):
        custom = Circuit("circuits/custom.json").config
        with TemporaryDirectory() as folder:
            p = Path(folder)/"example.json"
            for change in (dict(repeat=1),dict(repeat=4),dict(speed_mps=2),
                           dict(lane_m=-1),dict(direction="sideways"),
                           dict(segments=[["arc",2,180]]),
                           dict(segments=[["arc",4,-360],["arc",4,180]]),
                           dict(segments=[["straight",5],["arc",4,160]])):
                p.write_text(json.dumps(custom | change))
                with self.assertRaises(ValueError):
                    Circuit(p)
            p.write_text(json.dumps(custom | dict(direction="reverse")))
            self.assertGreater(Circuit(p).yaw[-1],0)

    def test_progress_and_footprint(self):
        road = Circuit("circuits/custom.json")
        lap = Lap(road)
        # Synthetic scoring inputs only. No simulator or motor commands.
        def score(i,offset=0):
            pos = road.center[i]
            tire = np.tile(np.r_[pos,road.left[i]],(1,4,1))
            tire[0,0,0] += offset
            lap.update(pos[None,:],tire,0)
        for i in (0,-2,0,1,0):
            score(i)
        self.assertAlmostEqual(lap.s,0)
        score(0,road.width-.01)
        self.assertIsNotNone(lap.exit)
        for i in range(len(road.arc)):
            score(i)
        self.assertAlmostEqual(lap.s,road.length)
