"""Check a saved probe by resimulating every control interval offline."""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np

from bridge import load, require


def replay(path):
    m = load()
    d = mj.MjData(m)
    with np.load(path, allow_pickle=False) as data:
        samples = data["samples"]
        frames = data.get("rgb", np.empty(0))
        commands = data["commands"]
    require(
        len(samples) > 1 and samples.shape[1] == 14 and np.isfinite(samples).all(),
        "Invalid samples",
    )
    require(np.all(np.diff(samples[:, 0]) > 0), "Wall clock discontinuity")
    if frames.size:
        require(
            frames.shape == (len(samples), 240, 320, 3)
            and frames.dtype == np.uint8
            and np.any(frames != frames[0]),
            "Invalid or static video",
        )
    for sent, applied, value in commands:
        i = np.searchsorted(samples[:, 0], applied)
        require(
            0 <= applied - sent <= 0.5 and i < len(samples) and samples[i, 8] == value,
            "Command mismatch",
        )
    errors = []
    for row in samples:
        steps = round((row[1] - d.time) / m.opt.timestep)
        require(0 < steps <= 100, "Invalid time step")
        d.ctrl[:] = row[8:]
        mj.mj_step(m, d, nstep=steps)
        if frames.size:
            mj.mj_forward(m, d)
        errors.append(np.max(np.abs(d.qpos - row[2:8])))
    print(
        path.name,
        len(samples),
        "states",
        len(frames),
        "frames",
        len(commands),
        "commands",
        "max error rad",
        max(errors),
        "wall interval p50/p95 ms",
        np.percentile(np.diff(samples[:, 0]) * 1000, [50, 95]),
    )
    require(max(errors) < 1e-7, "Replay diverged")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    for path in parser.parse_args().files:
        replay(path)
