"""Offline physics regression tests with the same exported arm as test_vehicle."""

import unittest
import numpy as np
import mujoco as mj
import teaching as t


class TeachingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = t.build()

    def test_exclusive_inputs(self):
        wheel = t.reference("sweep")
        arm = np.zeros((120, 6))
        for args in [{}, dict(wheel=wheel, arm=arm), dict(wheel=wheel + 1), dict(arm=arm + 5)]:
            with self.assertRaises(ValueError):
                t.run(self.m, **args)

    def test_delay_sign(self):
        x = np.sin(np.arange(2000) * 0.01)
        self.assertEqual(t.delay_ms(x, np.roll(x, 21)), 42)
        self.assertEqual(t.delay_ms(x, np.roll(x, -15)), -30)

    def test_backdrive_and_reproduction(self):
        for profile in t.PROFILES:
            with self.subTest(profile=profile):
                runs, stats = t.experiment(self.m, profile)
                base = runs["teach"]
                self.assertEqual(base["arm_q"].shape, (6001, 6))
                self.assertEqual(base["arm_dq"].shape, (6001, 6))
                self.assertGreater(np.ptp(base["arm_q"][:, 0]), 0.14)
                self.assertGreater(np.ptp(base["angle"]), 0.45)
                self.assertFalse(base["force"][:, :6].any())
                self.assertGreater(stats["teach"]["peak_teacher_Nm"], 0.02)
                self.assertLessEqual(stats["teach"]["peak_teacher_Nm"], t.TORQUE)
                for key, r in runs.items():
                    self.assertEqual(stats[key]["limit_violations"], 0)
                    self.assertLess(stats[key]["gap_mm"], 1)
                    self.assertGreater(stats[key]["path_m"], 4)
                    np.testing.assert_allclose(r["angle"], r["qpos"][:, 13])
                    # Tire servo references must come from measured wheel rotation.
                    curvature = np.tan(np.clip(r["angle"][:-1], -0.36, 0.36)) / t.vehicle.BASE
                    for sign, side in ((1, "l"), (-1, "r")):
                        idx = self.m.actuator("turn_f" + side).id
                        expected = np.arctan(
                            t.vehicle.BASE
                            * curvature
                            / (1 - sign * t.vehicle.TRACK * curvature / 2)
                        )
                        np.testing.assert_allclose(r["ctrl"][:, idx], expected, atol=1e-12)
                    if key == "teach":
                        continue
                    self.assertFalse(r["force"][:, -1].any())
                    self.assertGreater(stats[key]["peak_arm_Nm"], 0.1)
                    first = 0 if key == "direct" else 1
                    expected = np.repeat(base["arm_q"][t.HOLD :: t.HOLD, first:], t.HOLD, axis=0)
                    np.testing.assert_array_equal(r["ctrl"][:, first:6], expected)
                self.assertLess(stats["direct"]["wheel_mae_rad"], 0.03)
                corrected = stats["corrected"]
                self.assertLess(corrected["wheel_mae_rad"], 0.004)
                self.assertLess(abs(corrected["lag_ms"]), 10)
                self.assertLess(corrected["xy_peak_mm"], 10)
                self.assertLess(corrected["xy_peak_mm"], stats["direct"]["xy_peak_mm"])

    def test_grasp_transmits_wheel_torque(self):
        # First 50 ms, before the released peg can strike a jaw pad.
        m = self.m
        m.opt.disableactuator = 1 << t.ARM
        travel = []
        for connected in (True, False):
            d = mj.MjData(m)
            d.eq_active[m.equality("grasp").id] = connected
            d.ctrl[-1] = 0.09
            mj.mj_step(m, d, nstep=25)
            self.assertFalse(d.actuator_force[:6].any())
            self.assertGreater(d.joint("steering").qpos[0], 0.003)
            travel.append(abs(d.qpos[7]))
        self.assertGreater(travel[0], 0.001)
        self.assertLess(travel[1], travel[0] * 0.1)

    def test_group_masks_even_with_nonzero_inputs(self):
        for disabled, inactive, active in [(1, slice(0, 6), -1), (2, -1, 0)]:
            self.m.opt.disableactuator = 1 << disabled
            d = mj.MjData(self.m)
            d.ctrl[:6] = 0.05
            d.ctrl[-1] = 0.2
            mj.mj_step(self.m, d)
            self.assertFalse(d.actuator_force[inactive].any())
            self.assertNotEqual(d.actuator_force[active], 0)
