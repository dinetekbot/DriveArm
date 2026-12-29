import unittest
from dataclasses import replace
import numpy as np
from stress import Case, Course, scene, clearance, t, mj, TIRE, TRACK, BASE
import roads
from stress_suite import suite


class StressTests(unittest.TestCase):
    def test_original(self):
        r = roads.Road("straight", "eval", 0)
        self.assertEqual(r.id, Course(suite()[0]).id)
        self.assertAlmostEqual(r.width, 0.928)
        m = t.build(r)
        _, b, d = scene(suite()[0])
        for k in [
            "body_pos",
            "body_mass",
            "geom_pos",
            "geom_size",
            "actuator_gainprm",
            "light_dir",
        ]:
            np.testing.assert_allclose(getattr(m, k), getattr(b, k))
        self.assertEqual(b.opt.disableactuator, 1 << t.TEACHER)
        self.assertAlmostEqual(min(clearance(r, b, d)[1]), r.width - TRACK / 2 - 0.038)

    def test_cases(self):
        self.assertEqual(len(suite()), len(set(c.name for c in suite())))
        for c in suite():
            r = Course(c)
            self.assertEqual(r.id, Course(c).id)
            self.assertLess(r.curvature, r.max_k)
            self.assertTrue(np.all(np.diff(r.center[:, 1]) < 0))
            self.assertAlmostEqual(r.locate(r.center[20 + 10 * c.length])[0], c.length)
        for kw in [dict(speed=0.85), dict(peak=0.6), dict(offset=0.6)]:
            with self.assertRaises(ValueError):
                Course(Case("invalid", 1, **kw))

    def test_speeds(self):
        for speed in (0.55, 0.65, 0.75):
            c = Case("check", 1, speed=speed)
            _, m, d = scene(c)
            for i in range(1000):
                t.vehicle.drive(d, 0, min(0.9 * t.DT * (i + 1), speed))
                mj.mj_step(m, d)
            self.assertAlmostEqual(-d.qvel[1], speed, delta=0.04)
            self.assertFalse(any(d.warning.number))
            self.assertEqual(d.actuator_force[-1], 0)
            self.assertLess(abs(d.sensor("angle").data[0]), 0.01)
            self.assertLess(speed * (1 + np.tan(0.36) * TRACK / (2 * BASE)) / TIRE, 8)

    def test_variants(self):
        _, m, _ = scene(Case("standard", 0))
        for c in [
            Case("physical", 3, mass=1.2, friction=0.8, steering=0.8, wheelbase=1.2),
            Case("negative", 3, mass=0.8, friction=1.2, steering=1.2, wheelbase=0.9),
            *[x for x in suite() if x.level == 3],
        ]:
            r, b, d = scene(c)
            self.assertAlmostEqual(b.body_mass.sum(), m.body_mass.sum() * c.mass)
            self.assertAlmostEqual(b.body("hub_fr").pos[1], -BASE * c.wheelbase / 2)
            self.assertAlmostEqual(b.geom("rubber_fl").friction[0], 1.2 * c.friction)
            self.assertGreater(min(clearance(r, b, d)[1]), 0)
            self.assertAlmostEqual(d.qpos[0], c.offset)
            self.assertEqual(b.opt.disableactuator, 1 << t.TEACHER)
