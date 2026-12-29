"""Pure configuration tests. No simulation, webcam or ML libraries."""
import argparse
import json
from pathlib import Path
import tempfile
import unittest

import curriculum as cur


class CurriculumTests(unittest.TestCase):
    def choose(self, *args):
        p = argparse.ArgumentParser()
        cur.options(p)
        p.add_argument("--road")
        p.add_argument("--speed", type=float)
        p.add_argument("--seed", type=int)
        return cur.select(p.parse_args(args))

    def test_presets(self):
        self.assertEqual(len(cur.BANK), 46)
        self.assertEqual(self.choose("--scenario", "speed75").speed, 0.75)
        self.assertEqual(self.choose("--scenario", "long50").length, 50)
        self.assertEqual(self.choose("--scenario", "combined"), cur.BANK["combined"])

    def test_override(self):
        c = self.choose("--scenario", "bends", "--visual", "dim", "--level", "3",
                        "--heading", "-5", "--mass", "1.1", "--speed", "0.65")
        self.assertEqual((c.kind, c.light, c.level, c.heading, c.mass, c.speed),
                         ("weave", 0.65, 3, -5, 1.1, 0.65))
        with self.assertRaises(ValueError):
            self.choose("--scenario", "control", "--speed", "0.9")

    def test_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i, (split, ok) in enumerate([("train", True), ("eval", True), ("train", False)]):
                path = root / f"drive-{i}.npz"
                path.touch()
                path.with_suffix(".quality.json").write_text(json.dumps(dict(
                    split=split, accepted=ok, scenario_json='{"name":"dim"}')))
            row = cur.manifest(root)["scenarios"]["dim"]
            self.assertEqual((row["accepted_train"], row["rejected_train"], row["eval_count"]),
                             (1, 1, 1))
