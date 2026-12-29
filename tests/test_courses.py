"""Temporary integration fixtures only. Never add test drives to a human dataset."""

import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import mujoco as mj
import numpy as np

import collect
import drive
import finger
import roads
import teaching as t


class Courses(unittest.TestCase):
    def test_layouts(self):
        seen = set()
        for kind in roads.KINDS:
            for split in roads.SPLITS:
                for seed in range(100):
                    r = roads.Road(kind, split, seed)
                    self.assertNotIn(r.id, seen)
                    seen.add(r.id)
                    self.assertLess(np.max(abs(np.diff(r.yaw))) * 10, 0.24)
                    self.assertAlmostEqual(r.locate(r.center[100])[0], 8)
                    if kind == "straight":
                        self.assertTrue((r.yaw == 0).all())
                    elif kind == "s":
                        self.assertGreater(np.diff(r.yaw).max(), 0.01)
                        self.assertLess(np.diff(r.yaw).min(), -0.01)
                    else:
                        self.assertGreater(r.center[-1, 0] * (1 if kind == "left" else -1), 0)
        a = roads.Road("s", "train", 9)
        self.assertEqual(roads.Road.restore(a.metadata()).id, a.id)
        with self.assertRaises(ValueError):
            roads.Road.restore(a.metadata() | {"split": "eval"})

    def test_right_lane(self):
        from xml.etree import ElementTree as ET

        for kind in roads.KINDS:
            r = roads.Road(kind, "train", 0)
            np.testing.assert_array_equal(r.center[20], [0, 0])
            np.testing.assert_allclose(r.lateral(r.divider), r.width, atol=0.0001)
            world = ET.Element("worldbody")
            r.draw(world)
            markings = [g for g in world if g.get("material") == "line"]
            lines = [
                (np.fromstring(g.get("pos"), sep=" "), np.fromstring(g.get("size"), sep=" "))
                for g in markings
            ]
            finish = [(pos, size) for pos, size in lines if pos[2] == 0.0024]
            self.assertEqual(len(finish), 1)
            np.testing.assert_allclose(finish[0][0][:2], r.center[100])
            self.assertAlmostEqual(finish[0][1][0], r.width)
            dashed = np.array([pos[:2] for pos, size in lines if size[0] == 0.014])
            np.testing.assert_allclose(r.lateral(dashed), r.width, atol=0.0001)
            edges = np.array([pos[:2] for pos, size in lines if size[0] == 0.022])
            np.testing.assert_allclose(r.lateral(edges[::2]), -r.width, atol=0.0001)
            np.testing.assert_allclose(r.lateral(edges[1::2]), 3 * r.width, atol=0.0003)

    def test_tire_events(self):
        road = roads.Road("straight", "train", 0)
        for side, tire, boundary in [(1, "fl", "divider"), (-1, "fr", "right edge")]:
            q = np.zeros((11, 7))
            q[:, 3] = 1
            q[3, 0] = side * (road.width - t.vehicle.TRACK / 2 + 0.003)
            stats = collect.lane_metrics(road, {"qpos": q})
            info = stats["tires"][tire]
            self.assertEqual(info["first_s"], 0.006)
            self.assertAlmostEqual(info["min_clearance_mm"], -3)
            self.assertEqual(info["boundary"], boundary)
            with self.assertRaisesRegex(ValueError, "active replay"):
                collect.require_lane(road, stats, "active replay")

    def test_legacy(self):
        old = roads.Road("straight", "train", 0, roads.LEGACY)
        data = old.metadata()
        data.pop("traffic")
        self.assertEqual(roads.Road.restore(data).id, old.id)
        self.assertNotEqual(old.id, roads.Road("straight", "train", 0).id)
        with self.assertRaises(ValueError):
            roads.Road.restore(data | {"traffic": roads.TRAFFIC})

    def test_render(self):
        frames = []
        for kind in roads.KINDS:
            m = t.build(roads.Road(kind, "train", 0))
            e = drive.Episode(m, False)
            with mj.Renderer(m, height=200, width=320) as renderer:
                rgb = drive.observation(renderer, e.d)
                self.assertGreater((rgb[70:150].min(axis=2) > 200).sum(), 80)
                frames.append(rgb.tobytes())
        self.assertEqual(len(set(frames)), 4)

    def test_reject(self):
        stats = dict(
            peak_teacher_Nm=0,
            limit_violations=0,
            gap_mm=0.02,
            wheel_mae_rad=0.003,
            xy_peak_mm=4,
            peak_arm_Nm=2,
        )
        for key in stats:
            with self.assertRaises(ValueError):
                collect.gate(stats | {key: float("inf")})
        groups, seen = {}, set()
        report = dict(layout="same", split="train")
        data = dict(arm_q=np.zeros(6), propulsion=np.zeros(1))
        collect.register(groups, seen, report, data)
        with self.assertRaises(ValueError):
            collect.register(groups, seen, report, data)
        with self.assertRaises(ValueError):
            collect.register(groups, seen, report | {"split": "eval"}, data | {"arm_q": np.ones(6)})

    def test_incomplete(self):
        r = roads.Road("left", "eval", 3)
        e = drive.Episode(t.build(r), True, road=r)
        c = finger.Steering(stopped=False)
        with tempfile.TemporaryDirectory() as folder:
            for i in range(3):
                e.tick(np.zeros((200, 320, 3), np.uint8), 0, c, i / 10, 0)
            path = e.save(Path(folder))
            report = json.loads(path.with_suffix(".quality.json").read_text())
            self.assertFalse(report["accepted"])
            self.assertIn("peak_arm_Nm", report["replay"])
            self.assertIn("Incomplete", report["reason"])
            with self.assertRaisesRegex(ValueError, "collect.py"):
                collect.hd.export(path, Path(folder) / "bypass", "corrected")

    def test_selector(self):
        args = SimpleNamespace(
            gain=0.55,
            dead=3,
            smooth=0.08,
            timeout=0.65,
            camera=0,
            record=True,
            speed=0.45,
            seed=7,
            road="straight",
            scenario=None,
            seconds=60,
        )
        course = roads.Road(args.road, "train", args.seed)
        m = t.build(course)
        with patch.object(finger, "Camera") as camera, patch.object(
            drive, "cv2"
        ) as ui, patch.object(
            drive, "observation", return_value=np.zeros((200, 320, 3), np.uint8)
        ), patch.object(
            drive, "dashboard"
        ), patch.object(
            drive, "closed", return_value=False
        ):
            camera.return_value.error = None
            camera.return_value.latest = None
            ui.waitKey.side_effect = [ord("r"), ord("4"), ord("n"), ord("q")]
            self.assertTrue(drive.live(m, args, None, course))
            self.assertEqual(args.road, "s")
            self.assertTrue(drive.live(m, args, None, course))
            self.assertEqual(args.seed, 8)
            self.assertFalse(drive.live(m, args, None, course))
            self.assertEqual(camera.return_value.close.call_count, 3)

    def test_bends(self):
        # Open-loop mechanical feasibility only. No images or drives saved.
        for kind in ("left", "right", "s"):
            r = roads.Road(kind, "train", 0)
            m = t.build(r)
            speed = np.minimum(np.arange(9200) * t.DT * 0.9, 0.45)
            curvature = np.interp(np.cumsum(speed) * t.DT, r.arc, np.gradient(r.yaw, 0.1))
            base = t.run(m, wheel=np.arctan(t.vehicle.BASE * curvature), speed=speed)
            results, stats = t.reproduce(m, base)
            collect.gate(stats["corrected"])
            for run in (base, results["corrected"]):
                self.assertGreater(collect.check_path(r, run), roads.FINISH)
            print(kind, stats["corrected"])

    def test_collection(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for split, speed in [("train", 0.55), ("train", 0.50), ("eval", 0.53)]:
                road = roads.Road("straight", split, 7)
                m = t.build(road)
                m.vis.quality.offsamples = 0
                e = drive.Episode(m, True, speed, road)
                control = finger.Steering(stopped=False)
                with mj.Renderer(m, height=200, width=320) as renderer:
                    while road.locate(e.d.qpos[:2])[0] < roads.FINISH:
                        self.assertLess(e.d.time, 20)
                        e.tick(drive.observation(renderer, e.d), 0, control, e.d.time, 0)
                path = e.save(folder)
                report = json.loads(path.with_suffix(".quality.json").read_text())
                self.assertTrue(report["accepted"], report)
                self.assertIsNone(e.save(folder))
            np.savez(folder / "drive-legacy.npz", kind="straight")
            collect.export(folder, folder / "batch")
            result = json.loads((folder / "batch/manifest.json").read_text())
            self.assertEqual(sorted(len(g["episodes"]) for g in result["groups"].values()), [1, 2])
            self.assertEqual(list(result["rejected"]), ["drive-legacy.npz"])
