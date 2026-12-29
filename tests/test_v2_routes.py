from pathlib import Path
import unittest
import numpy as np
from challenge import route, Lap
from stress import Course, Case

class DemoRoutes(unittest.TestCase):
    def test_routes(self):
        for level in ('left','right','easy','normal','hard'):
            key = level if level in ("left", "right") else "v2-"+level
            p = Path("circuits") / (key+".json")
            r = route(p)
            self.assertEqual(r.digest,p.with_suffix('.sha256').read_text().strip())
            if level=='hard':
                self.assertAlmostEqual(r.width,1.2)
                continue
            if level=='normal':
                baseline = Course(Case('bends',1,'weave',length=15,transition=1.4))
                np.testing.assert_allclose(r.center[:171],baseline.center[:171])
            # Unit-test only the progress meter with centerline samples.
            lap = Lap(r)
            for xy in r.center[(r.arc>=0)&(r.arc<=r.length+.1)]:
                tires = np.zeros((1,4,4))
                tires[:,:,:2] = xy
                tires[:,:,2] = 1
                lap.update(xy[None,:],tires,lap.samples)
            self.assertGreaterEqual(lap.s,r.length)
            self.assertIsNone(lap.exit)
