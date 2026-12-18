"""Offline Studio checks."""
import unittest

import numpy as np

import bridge
from studio_probe import motion


@unittest.skipUnless(bridge.SOURCE.is_file(), "Export the isolated SO-101 first")
class StudioTests(unittest.TestCase):
    def test_full_sweep(self):
        samples = []
        for i, d in motion(bridge.load()):
            self.assertEqual(d.ncon, 0)
            self.assertFalse(d.ctrl[1:].any())
            samples.append(d.qpos[0])
        self.assertEqual(len(samples), 1200)
        self.assertAlmostEqual(d.time, 60)
        self.assertLess(min(samples), -np.radians(44))
        self.assertGreater(max(samples), np.radians(44))
        self.assertLess(abs(samples[-1]), np.radians(.2))
