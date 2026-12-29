import tempfile
import unittest
import zipfile
from pathlib import Path

from workstation import commands, DIGEST
import recovery


class WorkstationTest(unittest.TestCase):
    def test_no_implicit_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                commands("resume", Path(tmp))

    def test_segment(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for step in [1500, 500]:
                with zipfile.ZipFile(folder / f"resume-{step}.zip", "w") as z:
                    z.writestr("training_state/training_step.json", '{"step":%d}' % step)
            cmd, = commands("resume", folder)
            self.assertEqual(cmd[-2:], ["--resume", str(folder / "resume-1500.zip")])
            self.assertEqual(cmd[6:10], ["--save-every", "250", "--saves", "1"])
            with self.assertRaises(RuntimeError):
                commands("new", folder)
            self.assertEqual(commands("export", folder)[0][-1], cmd[-1])

    def test_private_archive(self):
        archive = Path("outputs/DriveArm-Dataset.zip")
        if not archive.exists():
            self.skipTest("Private ZIP absent")
        with tempfile.TemporaryDirectory() as tmp:
            recovery.extract_dataset(archive, Path(tmp), DIGEST)
            self.assertTrue((Path(tmp) / "meta/info.json").exists())
