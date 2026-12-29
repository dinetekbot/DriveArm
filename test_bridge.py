"""Offline checks. No authentication, network or real devices."""

import queue
import unittest
from unittest.mock import patch

import bridge as b
from camera_probe import mark, decode


class ProbeTests(unittest.TestCase):
    def test_only_current_authorized_target(self):
        expected = (10, 0.08, "peer")
        p = dict(
            timestamp=10, session_id="peer", source_type="sim_tele", target_positions={"_1": 0.08}
        )
        self.assertEqual(b.accept(p, expected, 10.2), 0.08)
        for change in [
            dict(source_type="sim"),
            dict(session_id="else"),
            dict(timestamp=9),
            dict(target_positions={"_1": 0.08, "_2": 0.1}),
            dict(target_velocities={}),
        ]:
            with self.assertRaises(SystemExit):
                b.accept(p | change, expected, 10.2)
        for now in [9, 10.51]:
            with self.assertRaises(SystemExit):
                b.accept(p, expected, now)
        with self.assertRaises(SystemExit):
            b.accept(p, None, 10.2)

    def test_counter(self):
        rgb = b.np.zeros((240, 320, 3), dtype=b.np.uint8)
        for n in range(1, 201):
            self.assertEqual(decode(mark(rgb, n)), n)
        self.assertFalse(rgb.any())

    @unittest.skipUnless(b.SOURCE.is_file(), "Export the isolated SO-101 first")
    def test_physics_and_echo(self):
        m = b.load()
        d = b.mj.MjData(m)
        link = object.__new__(b.Link)
        link.ready = lambda: None
        link.session = "local"
        link.inbox = queue.Queue()
        link.commands = []
        link.pending = (10, 0.08, "peer")
        link.inbox.put(dict(session_id="local", source_type="sim"))
        link.inbox.put(
            dict(
                timestamp=10,
                session_id="peer",
                source_type="sim_tele",
                target_positions={"_1": 0.08},
            )
        )
        with patch("bridge.time.time", return_value=10.2):
            link.receive(d)
        self.assertFalse(d.qpos.any())
        self.assertEqual(list(d.ctrl), [0.08, 0, 0, 0, 0, 0])
        b.mj.mj_step(m, d, nstep=1000)
        self.assertAlmostEqual(d.qpos[0], 0.08, delta=0.01)
        d.ctrl[0] = 0
        b.mj.mj_step(m, d, nstep=1000)
        self.assertAlmostEqual(d.qpos[0], 0, delta=0.01)
