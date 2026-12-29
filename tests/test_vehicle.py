"""Headless, independent runs on the generated roadster."""

import math
import unittest

import mujoco as mj
import numpy as np

import vehicle


class RoadsterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = mj.MjModel.from_xml_path(str(vehicle.build()))

    def test_structure(self):
        model = self.model
        self.assertEqual((model.nv, model.nu), (19, 10))
        self.assertEqual(model.joint("vehicle").type[0], mj.mjtJoint.mjJNT_FREE)
        self.assertEqual(model.sensor("angle").objid[0], model.joint("steering").id)
        self.assertNotIn(model.joint("steering").id, model.actuator_trnid[:, 0])
        for name in ("road", "cockpit"):
            self.assertEqual(model.camera(name).bodyid[0], model.body("chassis").id)
        # With no physical wheel rotation, a shoulder command cannot steer the tires.
        data = mj.MjData(model)
        mj.mj_forward(model, data)
        vehicle.drive(data, -0.09, 0.45)
        for name in ("turn_fl", "turn_fr"):
            self.assertEqual(data.actuator(name).ctrl[0], 0)

    def trial(self, scenario):
        model = self.model
        data = mj.MjData(model)
        rubber = {model.geom("rubber_" + k).id for k in vehicle.CORNERS}
        ground = model.geom("cyberwave_ground_plane_collision").id
        worst_gap = 0.0
        speeds = []
        for i in range(round(6 / model.opt.timestep)):
            vehicle.step(model, data, scenario)
            if i % 10:
                continue
            angle = data.sensor("angle").data[0]
            self.assertLess(abs(angle), vehicle.steering.LIMIT)
            gap = np.linalg.norm(data.site("hand_site").xpos - data.site("peg_site").xpos)
            worst_gap = max(worst_gap, gap)
            if data.time > 0.5:
                contacts = {g for c in data.contact if ground in c.geom for g in c.geom}
                self.assertTrue(rubber <= contacts)
            if data.time > 3:
                speeds.append(np.linalg.norm(data.qvel[:2]))
        self.assertTrue(np.isfinite(data.qpos).all())
        self.assertFalse(any(w.number for w in data.warning))
        self.assertLess(worst_gap, 0.001)
        x, y, z = data.qpos[:3]
        self.assertAlmostEqual(z, vehicle.DECK, delta=0.005)
        r = data.body("chassis").xmat.reshape(3, 3)
        yaw = math.atan2(r[1, 0], r[0, 0])
        wheel = data.sensor("angle").data[0]
        fl, fr = [data.joint("yaw_" + n).qpos[0] for n in ("fl", "fr")]
        print(
            f"{scenario:10} wheel {wheel:+.5f}, front {fl:+.5f} {fr:+.5f} rad, "
            f"xy {x:+.4f} {y:+.4f} m, yaw {yaw:+.4f} rad, "
            f"speed {np.mean(speeds):.4f} m/s, max gap {1000*worst_gap:.4f} mm"
        )
        if scenario == "stationary":
            self.assertLess(math.hypot(x, y), 0.005)
        else:
            self.assertLess(y, -1.6)
            self.assertLess(max(abs(s - 0.45) for s in speeds), 0.02)
            for name in vehicle.CORNERS:
                self.assertGreater(data.joint("spin_" + name).qpos[0], 12)
        if scenario == "straight":
            self.assertLess(max(abs(x), abs(yaw), abs(wheel), abs(fl), abs(fr)), 0.01)
        else:
            sign = -1 if scenario == "right" else 1
            self.assertGreater(sign * wheel, 0.2)
            self.assertGreater(min(sign * fl, sign * fr), 0.18)
            self.assertGreater(sign * (abs(fl) - abs(fr)), 0.015)
            if scenario != "stationary":
                self.assertGreater(sign * x, 0.5)
                self.assertGreater(sign * yaw, 0.4)

    def test_runs(self):
        for scenario in ("stationary", "straight", "left", "right"):
            with self.subTest(scenario=scenario):
                self.trial(scenario)


if __name__ == "__main__":
    unittest.main()
