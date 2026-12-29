"""Offline regression tests only. Replaying archived motor labels is not a new rollout."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import stress_run as run
from stress import Case


class TraceTest(unittest.TestCase):
    def test_original_trace(self):
        root = Path("outputs/autonomy")
        archived = root / "5000-eval-straight-0.json"
        if not archived.exists():
            self.skipTest("Baseline trace unavailable")
        old = json.loads(archived.read_text())
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            run, "OUT", Path(tmp)
        ), patch.object(run.torch.cuda, "synchronize"), patch.object(run, "predict") as replay:
            replay.side_effect = [np.array([row[4:]], dtype=np.float32) for row in old["trace"]]
            run.evaluate(Case("baseline", 0, "straight", 0), None)
            result = json.loads((Path(tmp) / "baseline.json").read_text())
            self.assertEqual(len(result["trace"]), len(old["trace"]))
            self.assertAlmostEqual(old["center_mae_m"], result["mae_m"], places=5)
            self.assertEqual(result["center"]["compliance"], 1)
            self.assertLess(result["footprint"]["clearance_m"], result["center"]["clearance_m"])
            self.assertEqual(result["teacher_Nm"], 0)
            self.assertEqual(result["warnings"], 0)
            for call in replay.call_args_list:
                self.assertEqual(len(call.args), 3)
                self.assertEqual(tuple(call.args[1].shape), (3, 200, 320))
                self.assertEqual(tuple(call.args[2].shape), (6,))
