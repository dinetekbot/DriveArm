"""Offline tests for moving a recovery archive across runtimes."""

import json
import sys
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
import hashlib
import recovery
import train_colab as tc
import package_training as pkg


class Recovery(TestCase):
    def test_live_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            recovery.verify_storage(folder)
            log = folder / "training.log"
            for _ in range(2):
                recovery.stream(
                    [
                        sys.executable,
                        "-u",
                        "-c",
                        "print('step 1'); import sys; print('stderr',file=sys.stderr)",
                    ],
                    log,
                )
            self.assertEqual(log.read_text().splitlines(), ["step 1", "stderr"] * 2)
            with self.assertRaises(RuntimeError):
                recovery.stream([sys.executable, "-c", "raise SystemExit(1)"], log)

    def test_transfer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            backup = root / "backup"
            for step in (1500, 1750, 1875):
                folder = root / f"{step:06d}"
                state = folder / "training_state"
                state.mkdir(parents=True)
                (state / "training_step.json").write_text(json.dumps(dict(step=step)))
                model = folder / "pretrained_model"
                model.mkdir()
                (model / "config.json").write_text("{}")
                (model / "train_config.json").write_text('{"policy":{}}')
                (model / "policy_preprocessor.json").write_text(
                    '{"steps":[{"registry_name":"tokenizer_processor","config":{"tokenizer_name":"old"}}]}'
                )
                archive = tc.snapshot(folder, backup)
                self.assertEqual(recovery.latest(backup), archive)
                for source in [archive, folder]:
                    restored = tc.restore(source, root / "stage")
                    config = json.loads(
                        (restored / "pretrained_model/train_config.json").read_text()
                    )
                    self.assertEqual(config["policy"]["vlm_model_name"], str(tc.VLM.resolve()))
                    self.assertIn("old", (model / "policy_preprocessor.json").read_text())
            with self.assertRaises(FileNotFoundError):
                recovery.latest(root / "empty")

    def test_notebooks(self):
        for notebook in [pkg.NOTEBOOK, pkg.OUT / "DriveArm-Kaggle.ipynb"]:
            cells = json.loads(notebook.read_text())["cells"]
            code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
            for source in code:
                compile(source, "nb", "exec")
            script = "\n".join(code)
            self.assertIn("SAVE_EVERY=250", script)
            self.assertIn('MODE="resume"', script)
            self.assertIn("training.log", script)
            if "Kaggle" in notebook.name:
                self.assertNotIn("google.colab", script)
                self.assertIn("FILES_PERSISTENCE_CONFIRMED=False", script)
                self.assertIn("/kaggle/working", script)

    def test_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            digest = hashlib.sha256(pkg.ARCHIVE.read_bytes()).hexdigest()
            recovery.extract_dataset(pkg.ARCHIVE, root / "zip", digest)
            hashes = {n: hashlib.sha256((pkg.ROOT / n).read_bytes()).hexdigest() for n in pkg.FILES}
            recovery.extract_dataset(root / "zip", root / "expanded", hashes)
            for name in pkg.FILES:
                self.assertEqual(
                    (root / "expanded" / name).read_bytes(), (pkg.ROOT / name).read_bytes()
                )

    def test_segment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            backup = root / "store"
            cfg = tc.TrainPipelineConfig(
                dataset=tc.DatasetConfig(repo_id="drivearm/train"), steps=5000
            )

            def run(cfg):
                self.assertEqual(cfg.save_freq, 250)
                self.assertEqual(cfg.steps, 5000)
                for step in (250, 500, 750, 1000):
                    folder = root / "checkpoints" / f"{step:06d}"
                    state = folder / "training_state"
                    state.mkdir(parents=True)
                    (state / "training_step.json").write_text(json.dumps(dict(step=step)))
                    tc.official.update_last_checkpoint(folder)

            with patch.object(tc, "config", return_value=cfg), patch.object(
                tc.official, "train", run
            ):
                tc.train(4, False, backup=backup, saves=3)
            self.assertEqual(
                sorted(p.name for p in backup.glob("*.zip")),
                ["resume-000500.zip", "resume-000750.zip"],
            )
