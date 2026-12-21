"""Exercise the live teaching hook with recorded human inputs, headless and offline."""

import json
import shutil
import tempfile
from contextlib import chdir
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import cw_source as src
import drive


def check():
    root = Path("outputs").resolve()
    selected = json.loads((root / "lerobot/combined-84/allowlist.json").read_text())[0]
    path = root / "courses" / selected["file"]
    with np.load(path, allow_pickle=False) as raw:
        rgb, times, targets, stopped, qs, vs, indices = [
            raw[k]
            for k in [
                "rgb",
                "time",
                "requested",
                "stopped",
                "qpos",
                "qvel",
                "obs_index",
            ]
        ]
        speed = float(raw["propulsion"].max())
        road = drive.roads.Road.restore(raw)
    assert len(indices) == selected["frames"] and len(times) == len(indices) * 50 + 1
    with tempfile.TemporaryDirectory(dir=root) as tmp, chdir(tmp):
        p = Path("outputs/cw7")
        p.mkdir(parents=True)
        shutil.copy(root / "cw7/mujoco_scene.xml", p)
        (p / "assets").symlink_to(root / "cw7/assets", target_is_directory=True)
        model = drive.t.build(road)
    episode = drive.Episode(model, False, speed, road)

    def play():
        for i, j in enumerate(indices):
            control = SimpleNamespace(target=targets[i], stopped=stopped[i])
            episode.tick(rgb[i], None, control, times[j], 0.0)
            assert not np.any(episode.d.actuator_force[:6])

    with patch.object(src, "emit") as tx, patch.object(drive, "main", play):
        src.human()
        assert tx.call_count == len(indices)
        packets = [call.args[0] for call in tx.call_args_list]
        for key, expected in [("q", qs[indices, 7:13]), ("v", vs[indices, 6:12])]:
            np.testing.assert_allclose(
                [p[key] for p in packets], expected, atol=1e-7, rtol=0
            )
    print(
        "Teaching hook passed",
        len(indices),
        "human inputs, arm disabled, no camera opened",
    )


if __name__ == "__main__":
    check()
