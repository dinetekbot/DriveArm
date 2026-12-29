"""Offline compatibility tests for the Colab package and paused physical deployment."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import torch
from lerobot.utils.train_utils import save_training_state, load_training_state
import drive_policy as dp
import train_colab as tc
import package_training as pkg


class Training(unittest.TestCase):
    def test_mask(self):
        batch = {"action_is_pad": torch.arange(50)[None, :] > 0, "action": torch.zeros(1, 50, 6)}
        tc.mask(batch)
        self.assertEqual(int(batch["actions_id_pad"].sum()), 49)
        batch["action_is_pad"] = torch.zeros((1, 48), dtype=torch.bool)
        with self.assertRaises(ValueError):
            tc.mask(batch)

    def test_paused_physics(self):
        m = dp.t.build(dp.roads.Road("straight", "eval", 0))
        obs = []

        def fake(image, pose):
            self.assertEqual(tuple(image.shape), (3, 200, 320))
            self.assertEqual(tuple(pose.shape), (6,))
            obs.append(pose)
            return pose.numpy()

        out = dp.rollout(m, lambda data: np.zeros((200, 320, 3), np.uint8), fake, 2)
        self.assertAlmostEqual(out["sim_s"], 0.2)
        self.assertEqual(len(obs), 2)
        self.assertEqual(m.opt.disableactuator, 1 << dp.t.TEACHER)
        for bad in (np.zeros(7), np.full(6, np.nan), np.full(6, 1e6)):
            with self.assertRaises(ValueError):
                dp.rollout(m, lambda data: np.zeros((200, 320, 3), np.uint8), lambda *args: bad, 1)

    def test_recovery(self):
        # Exercise LeRobot optimizer, scheduler and RNG serialization with a tiny fixture.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = torch.nn.Linear(1, 1)
            opt = torch.optim.AdamW(model.parameters())
            sched = torch.optim.lr_scheduler.StepLR(opt, 1)
            model(torch.ones(1)).sum().backward()
            opt.step()
            sched.step()
            save_training_state(root / "000500", 500, opt, sched)
            archive = tc.snapshot(root / "000500", root / "backup")
            import contextlib

            with contextlib.chdir(root):
                folder = tc.restore(archive)
                fresh = torch.optim.AdamW(model.parameters())
                step, opt2, sched2 = load_training_state(
                    folder, fresh, torch.optim.lr_scheduler.StepLR(fresh, 1)
                )
                self.assertEqual(step, 500)
                self.assertEqual(sched2.last_epoch, sched.last_epoch)
                self.assertTrue(opt2.state)

    @unittest.skipUnless(pkg.NOTEBOOK.exists(), "Generate the private notebook first")
    def test_package(self):
        book = json.loads(pkg.NOTEBOOK.read_text())
        code = ["".join(c["source"]) for c in book["cells"] if c["cell_type"] == "code"]
        for cell in code:
            compile(cell, "notebook", "exec")
        self.assertIn(hashlib.sha256(pkg.ARCHIVE.read_bytes()).hexdigest(), "".join(code))
        self.assertIn("USE_DRIVE=False", "".join(code))
        self.assertIn('input("Type TRAIN', "".join(code))
        with zipfile.ZipFile(pkg.ARCHIVE) as archive:
            self.assertEqual(set(archive.namelist()), set(pkg.FILES))
            for name in pkg.FILES:
                self.assertEqual(archive.read(name), (pkg.ROOT / name).read_bytes())
            with tempfile.TemporaryDirectory() as tmp:
                archive.extractall(tmp)
                with patch.object(tc, "DATA", Path(tmp)):
                    tc.verify(tc.dataset())

    @unittest.skipUnless(tc.INIT.exists(), "Requires prepared local policy configuration")
    def test_resume_config(self):
        cfg = tc.config(4)
        cfg.validate()
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp)
            folder = checkpoint / "pretrained_model"
            cfg.save_pretrained(folder)
            (checkpoint / "training_state").mkdir()
            (checkpoint / "training_state/training_step.json").write_text('{"step":500}')

            def check(restored):
                restored.validate()
                self.assertTrue(restored.resume)
                self.assertEqual(restored.checkpoint_path, checkpoint)
                self.assertEqual(restored.policy.pretrained_path, folder)
                self.assertEqual(restored.steps, 5000)
                self.assertEqual(restored.rename_map, tc.MAP)

            with patch.object(tc.official, "train", check), patch.object(sys, "argv", ["test"]):
                tc.train(4, False, resume=checkpoint)
