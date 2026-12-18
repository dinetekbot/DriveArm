"""Offline input, safety and synchronized episode checks."""

import math
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
import drive
import finger
import teaching as t


class FingerTests(unittest.TestCase):
    def test_closed_window(self):
        err = drive.cv2.error("Qt receiver released")
        err.code = -27
        with patch("drive.cv2.getWindowProperty", side_effect=err):
            self.assertTrue(drive.closed())

    def test_pixel_direction(self):
        p = np.zeros((21, 2))
        p[8] = [-50, -50]
        self.assertAlmostEqual(finger.inclination(p), math.pi / 4)
        self.assertAlmostEqual(finger.inclination(p + [180, 210]), math.pi / 4)
        p[8] = [50, -50]
        self.assertAlmostEqual(finger.inclination(p), -math.pi / 4)
        p[8] = [0, -40]
        self.assertEqual(finger.inclination(p), 0.0)
        p[8] = [1, -1]
        self.assertIsNone(finger.inclination(p))

    def test_calibration_filter_and_limits(self):
        s = finger.Steering()
        self.assertFalse(s.calibrate(None))
        self.assertTrue(s.calibrate(0.1))
        self.assertEqual(s.update(0.12, 0, 0.1), 0)
        values = [s.update(1, i * 0.1, 0.1) for i in range(10)]
        self.assertTrue(np.all(np.diff(values) > 0))
        self.assertLessEqual(max(values), 0.3)
        self.assertLessEqual(max(np.diff([0] + values)), 0.100001)
        self.assertLess(abs(values[-1] - 0.3), 0.001)

    def test_loss_latched(self):
        s = finger.Steering(stopped=False)
        a = s.update(0.5, 0, 0.1)
        self.assertEqual(s.update(None, 0.1, 0.1), a)
        self.assertLess(s.update(None, 0.2, 0.1), a)
        self.assertFalse(s.stopped)
        s.update(None, 0.7, 0.1)
        self.assertTrue(s.stopped)
        s.update(0.4, 0.8, 0.1)
        self.assertTrue(s.stopped)

    def test_configurable_speed(self):
        m = t.build()
        with self.assertRaises(ValueError):
            drive.Episode(m, False, speed=0.61)
        e = drive.Episode(m, True, speed=0.55)
        s = finger.Steering(stopped=False)
        with tempfile.TemporaryDirectory() as folder:
            for i in range(15):
                e.tick(np.zeros((12, 16, 3), np.uint8), 0, s, i / 10, 0)
            with np.load(e.save(Path(folder))) as f:
                self.assertAlmostEqual(f["speed"][-1], 0.55, delta=0.01)
                self.assertEqual(f["propulsion"].max(), 0.55)
                replay = t.run(m, arm=f["arm_q"][t.HOLD::t.HOLD], speed=f["propulsion"])
                np.testing.assert_array_equal(replay["propulsion"], f["propulsion"])

    def test_capture_and_reproduction(self):
        m = t.build()
        e = drive.Episode(m, True)
        s = finger.Steering(stopped=False)
        for i, a in enumerate([0] * 5 + [0.33] * 12 + [-0.33] * 20 + [None] * 14):
            s.update(a, i * 0.1, 0.1)
            road = np.full((12, 16, 3), i, dtype=np.uint8)
            e.tick(road, a, s, i * 0.1, 0)
        with tempfile.TemporaryDirectory() as out:
            with np.load(e.save(Path(out)), allow_pickle=False) as f:
                self.assertEqual(f["arm_dq"].shape, (2551, 6))
                self.assertFalse(f["force"][:, :6].any())
                self.assertFalse(f["propulsion"][-200:].any())
                self.assertLess(f["speed"][-1], 0.03)
                self.assertGreater(f["angle"][850], 0.08)
                self.assertLess(f["angle"][1800], -0.08)
                self.assertGreater(f["qpos"][850, 0], 0)
                self.assertLess(f["gap"].max(), 0.001)
                self.assertEqual(f["valid"].sum(), 37)
                self.assertEqual(f["rgb"].shape, (51, 12, 16, 3))
                np.testing.assert_allclose(f["time"][f["obs_index"]], np.arange(51) / 10)
                runs, metrics = t.reproduce(m, f)
                for mode in ("direct", "corrected"):
                    self.assertFalse(runs[mode]["force"][:, -1].any())
                    np.testing.assert_array_equal(runs[mode]["propulsion"], f["propulsion"])
                self.assertLess(
                    metrics["corrected"]["wheel_mae_rad"], metrics["direct"]["wheel_mae_rad"]
                )
