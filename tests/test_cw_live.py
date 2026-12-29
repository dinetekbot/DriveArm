"""Local-only checks for the optional live monitor."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import cw_config
from cw_live import observe
from cw_source import PREFIX, SHA


class LiveMonitor(unittest.TestCase):
    def test_config(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(cw_config, "ROOT", Path(folder)), patch.dict(os.environ, {}, clear=True):
            self.assertFalse(cw_config.telemetry_enabled())
            config = Path(folder) / ".env.drivearm"
            config.write_text("DRIVEARM_TELEMETRY=true\nCYBERWAVE_API_KEY='private'\n")
            with self.assertRaises(SystemExit) as error:
                cw_config.telemetry_enabled()
            self.assertNotIn("private", str(error.exception))
            with config.open("a") as stream:
                for key in cw_config.IDS:
                    stream.write(f"CYBERWAVE_{key}_UUID=test\n")
            self.assertTrue(cw_config.telemetry_enabled())
            self.assertEqual(cw_config.setting("CYBERWAVE_API_KEY"), "private")
            os.environ["DRIVEARM_TELEMETRY"] = "false"
            self.assertFalse(cw_config.telemetry_enabled())

    def test_live_pipe(self):
        popen = subprocess.Popen
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"feed"
            def receiver(cmd, **kwargs):
                self.assertIn("--show", cmd)
                self.assertIn("--live", cmd)
                return popen([sys.executable, "-c",
                              "import sys;open(sys.argv[1],'w').write(sys.stdin.read())", str(path)], **kwargs)
            state = SimpleNamespace(time=0, qpos=np.arange(20.), qvel=np.arange(19.),
                                    sensor=lambda _: SimpleNamespace(data=[0.1]))
            with patch("cw_live.subprocess.Popen", receiver), observe("Left turn", True) as send:
                send(np.zeros((200,320,3), np.uint8), state)
            sample, done = [json.loads(line.removeprefix(PREFIX)) for line in path.read_text().splitlines()]
            self.assertEqual(sample["q"], state.qpos[7:13].tolist())
            self.assertNotIn("targets", sample)
            self.assertEqual(done, dict(done=True, sha=SHA, frames=1, case="Left turn", truncated=False))
