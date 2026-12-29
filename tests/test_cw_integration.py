"""Offline validation. No Cyberwave credentials, network, webcam or GPU needed."""

import json
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import cw_source as src
from cw_monitor import Receiver, decode, mark, number, own
from cw_sensor import SENSOR, provision, structure


class MonitorTest(unittest.TestCase):
    def setUp(self):
        self.rgb = np.random.default_rng(21).integers(
            0, 256, (200, 320, 3), dtype=np.uint8
        )
        self.d = SimpleNamespace(
            qpos=np.arange(20.0) * 0.001,
            qvel=np.arange(19.0) * 0.002,
            sensor=lambda _: SimpleNamespace(data=[0.05]),
            time=0.0,
        )
        self.sample = src.packet(self.rgb, self.d, "V2-7500")

    def test_synchronization_and_camera(self):
        rgb = decode(self.sample)
        self.assertTrue(np.array_equal(rgb, self.rgb))
        for i in (1, 145, 256, 1200):
            wire = mark(rgb, i)
            self.assertEqual(number(wire), i)
            self.assertTrue(np.array_equal(wire[:200], self.rgb))
        self.assertEqual(self.sample["q"], self.d.qpos[7:13].tolist())
        self.assertEqual(self.sample["v"], self.d.qvel[6:12].tolist())
        for change in [
            dict(mode="edge"),
            dict(q=[0] * 5),
            dict(v=[np.nan] * 6),
            dict(sim=1),
        ]:
            with self.assertRaises(ValueError):
                decode({**self.sample, **change})

    def test_no_target_or_foreign_session(self):
        p = dict(source_type="sim", session_id="own")
        self.assertTrue(own(p, "own"))
        for change in [
            dict(source_type="sim_tele"),
            dict(target_positions={}),
            dict(session_id="other"),
        ]:
            self.assertFalse(own({**p, **change}, "own"))

    def test_roundtrip(self):
        link = Receiver.__new__(Receiver)
        link.tx = Mock()
        link.sid = "single"
        link.samples = {}
        link.timestamps = {}
        link.matches = {}
        link.fault = threading.Event()
        link.buffer = Mock()
        link.check = Mock()
        link.publish(self.sample)
        a, k = link.tx.update_joints_state.call_args
        self.assertFalse(k["as_targets"])
        self.assertEqual(k["source_type"], "sim")
        link.receive(dict(k, positions=a[1]))
        self.assertFalse(link.fault.is_set())
        self.assertIn(1, link.matches)
        link.receive(dict(k, positions=a[1], velocities={}))
        self.assertTrue(link.fault.is_set())
        with self.assertRaises(SystemExit):
            link.publish(self.sample)

    def test_already_configured(self):
        schema = {"sensors": [dict(SENSOR, parent_link="base")]}
        c = Mock()
        with patch("cw_sensor.cw.inspect") as inspect:
            inspect.return_value.get_schema.return_value = schema
            inspect.return_value.list_camera_sensor_ids.return_value = ["color_camera"]
            provision(c, True)
        c.twins.add_sensor.assert_not_called()
        a = [{"name": "a"}, {"name": "b"}]
        self.assertEqual(
            structure(dict(joints=a, links=[], actuators=[])),
            structure(dict(joints=a[::-1], links=[], actuators=[])),
        )

    def test_accepted_human_sample(self):
        manifest = Path("outputs/lerobot/combined-84/allowlist.json")
        if not manifest.exists():
            self.skipTest("Local demonstration absent")
        path = Path("outputs/courses") / json.loads(manifest.read_text())[0]["file"]
        with np.load(path, allow_pickle=False) as data:
            self.assertEqual(np.abs(data["force"][:, :6]).max(), 0.0)
            self.assertLess(data["gap"].max(), 0.001)
            q, v, time, rgb, angle, index = [
                data[k] for k in ["qpos", "qvel", "time", "rgb", "angle", "obs_index"]
            ]
            for i, j in enumerate(index):
                d = SimpleNamespace(
                    time=time[j],
                    qpos=q[j],
                    qvel=v[j],
                    sensor=lambda _, j=j: SimpleNamespace(data=[angle[j]]),
                )
                sample = src.packet(rgb[i], d, "human")
                self.assertEqual(i, sample["step"])
                self.assertTrue(np.array_equal(decode(sample), rgb[i]))
                self.assertEqual(
                    set(sample), {"mode", "step", "sim", "q", "v", "wheel", "rgb"}
                )
