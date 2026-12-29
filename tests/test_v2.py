"""Small, synthetic tests. No model construction, webcam or simulation."""
import json
from pathlib import Path
import tempfile
import unittest

import v2


class Plan(unittest.TestCase):
    def setUp(self):
        self.rows = json.loads(v2.TARGET.read_text())["demonstrations"]

    def test_static(self):
        ids = list(self.rows)
        self.assertTrue(all(k.startswith("V2-") for k in ids))
        for key, skill, look, c in v2.recipes():
            row = self.rows[key]
            self.assertEqual((row["config_sha256"], row["skill"], row["visual"]),
                             (v2.signature(c), skill, look))
            self.assertGreater(row["initial_clearance_m"], 0)
            self.assertLess(row["required_turn_rad"], .36)
            self.assertLess(row["peak_drive_rad_s"], 8)
            self.assertEqual(row["split"], "train")
        self.assertEqual(len({r["layout"] for r in self.rows.values()}), len(ids))

    def test_accounting(self):
        key = next(iter(self.rows))
        row = self.rows[key]
        with tempfile.TemporaryDirectory() as tmp:
            for i, (split, ok) in enumerate([("train", False), ("eval", True),
                                               ("train", True), ("train", True)]):
                path = Path(tmp) / f"drive-{i}.npz"
                path.touch()
                path.with_suffix(".quality.json").write_text(json.dumps(dict(
                    demo_id=key, scenario_json=json.dumps(row["config"]), layout=row["layout"],
                    split=split, trajectory="same", frames=950, accepted=ok)))
            status = v2.progress(self.rows, Path(tmp))
            self.assertEqual(status["attempt_counts"], dict(accepted=1, rejected=1, excluded=2))
            self.assertEqual(status["next_id"], list(self.rows)[1])
            anchors = v2.balanced_starts(status)
            self.assertEqual(len(anchors), 25)
            self.assertEqual({len(set(a)) for a in anchors.values()}, {64})
            self.assertEqual(anchors[key+"/drive-2.npz"][-1], 900)

    def test_tire_corner_and_recovery(self):
        import numpy as np
        from types import SimpleNamespace
        road = SimpleNamespace(width=.8, lateral=lambda p: p[:, 0],
                               yaw=np.zeros(1), center=np.zeros((1,2)))
        q = np.zeros((501,7))
        q[:,3] = 1
        pose = np.zeros((501,4,4))
        pose[:,:,2] = 1
        run = dict(qpos=q, tire_pose=pose)
        metrics = dict(tires={k:{} for k in ("fl","fr","rl","rr")})
        v2.check_drive(road, run, metrics, "active", "recovery")
        self.assertEqual(metrics["recovery_s"], 0)
        q[0,0] = .12
        v2.check_drive(road, run, metrics, "active", "recovery")
        self.assertIsNone(metrics["recovery_s"])
        self.assertEqual(metrics["human_recovery_s"], 0)
        q[0,0] = .16
        with self.assertRaisesRegex(ValueError, "recovery"):
            v2.check_drive(road, run, metrics, "active", "recovery")
        pose[10,0,0] = .78
        with self.assertRaisesRegex(ValueError, "fl tire footprint outside at 0.020"):
            v2.check_drive(road, run, metrics, "teaching", "curve")

    def test_live_latch(self):
        import numpy as np
        from types import SimpleNamespace
        from recovery_feedback import Recovery
        from drive import recovery_panel
        road = SimpleNamespace(width=.8, lateral=lambda p: p[:,0], yaw=np.zeros(1),
                               center=np.zeros((1,2)),case=SimpleNamespace(heading=-15,offset=0))
        r = Recovery(road)
        self.assertEqual(r.angle_limit, 7.5)
        q = np.zeros((501,7))
        q[:,3] = 1
        q[:,0] = .12
        r.update(q[:1])
        for batch in np.split(q[1:],10):
            r.update(batch)
        q[0,0] = .20
        r.update(q[:1])
        self.assertEqual(r.start, [0,None])
        image = np.zeros((576,1120,3),np.uint8)
        self.assertEqual(recovery_panel(image,r,True).shape,(684,1120,3))
        self.assertFalse(image.any())
