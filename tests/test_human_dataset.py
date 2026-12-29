"""Checks against the original human trace. Run after the default export."""

import os
import unittest

import numpy as np

os.environ["HF_HUB_OFFLINE"] = "1"
import human_dataset as hd


@unittest.skipUnless(hd.SOURCE.is_file(), "Requires the private PR 16 human recording")
class HumanDrive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = hd.t.build()
        cls.base = hd.load(hd.SOURCE)
        cls.active = hd.load(hd.SOURCE.with_suffix(".corrected.npz"))
        cls.direct = hd.load(hd.SOURCE.with_suffix(".direct.npz"))

    def test_provenance_and_alignment(self):
        self.assertEqual(
            hd.digest(hd.SOURCE),
            "5d12c86b98d20d1272f025d51144cb0d3b4e42d37da38917ab164460804941b8",
        )
        hd.check_source(self.base)
        self.assertEqual(len(self.base["rgb"]), 150)
        targets = hd.labels(self.base, self.direct, "direct", self.model)
        self.assertEqual(targets.shape, (150, 6))
        np.testing.assert_array_equal(targets[-1], self.base["arm_q"][-1].astype(np.float32))
        adjusted = hd.labels(self.base, self.active, "corrected", self.model)
        self.assertGreater(np.max(abs(adjusted[:, 0] - targets[:, 0])), 0.001)
        np.testing.assert_array_equal(adjusted[:, 1:], targets[:, 1:])

    def test_invalid_source(self):
        for key in ("rgb", "time", "arm_q", "arm_dq", "valid", "obs_index"):
            with self.subTest(key=key), self.assertRaises((AssertionError, ValueError)):
                hd.check_source(self.base | {key: self.base[key][:-1]})
        with self.assertRaises(ValueError):
            hd.check_source(self.base | {"valid": np.zeros(150, dtype=bool)})
        with self.assertRaises(AssertionError):
            hd.labels(
                self.base,
                self.direct | {"ctrl": np.roll(self.direct["ctrl"], 1, axis=0)},
                "direct",
                self.model,
            )

    def test_writer_roundtrip(self):
        actions = hd.labels(self.base, self.active, "corrected", self.model)
        played = hd.t.run(
            self.model, arm=hd.validate(hd.ROOT, self.base, actions), speed=self.base["propulsion"]
        )
        hd.verify_replay(played, self.active)
        stats = hd.t.metrics(self.model, self.base, played)
        self.assertEqual(stats["limit_violations"], 0)
        self.assertLess(stats["wheel_mae_rad"], 0.004)
        self.assertLess(stats["xy_peak_mm"], 10)

    def test_chunk_boundary(self):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        ds = LeRobotDataset(
            hd.REPO,
            root=hd.ROOT,
            video_backend="pyav",
            delta_timestamps={hd.ACTION: [i / hd.FPS for i in range(50)]},
        )
        for idx, valid in [(0, 50), (100, 50), (148, 2), (149, 1)]:
            row = ds[idx]
            self.assertEqual(tuple(row["action"].shape), (50, 6))
            np.testing.assert_array_equal(row["action_is_pad"].numpy(), np.arange(50) >= valid)
            np.testing.assert_allclose(
                row["action"][:valid].numpy(),
                self.active["ctrl"][idx * 50 : (idx + valid) * 50 : 50, :6],
                atol=1e-7,
            )
