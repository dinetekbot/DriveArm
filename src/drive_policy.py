"""Paused-physics evaluation. No webcam, cloud, imitation targets or lane assistance."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np
import torch

import drive
from drivearm_policy import load, predict
from human_dataset import require
import roads
import teaching as t


def rollout(model, capture, infer, ticks):
    data = mj.MjData(model)
    model.opt.disableactuator = 1 << t.TEACHER
    mj.mj_forward(model, data)
    times = []
    trace = []
    began = perf_counter()
    for i in range(ticks):
        rgb = capture(data)
        image = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float() / 255
        pose = torch.tensor(data.qpos[7:13], dtype=torch.float32)
        before = data.time
        start = perf_counter()
        target = np.asarray(infer(image, pose))
        times.append(perf_counter() - start)
        require(data.time == before, "Physics advanced while waiting for inference")
        require(target.shape == (6,) and np.isfinite(target).all(), "Expected six finite radians")
        # Same launch ramp and cruise as the human drives. No steering from ground truth.
        speed = np.minimum(0.55, 0.9 * t.DT * (i * t.HOLD + np.arange(1, t.HOLD + 1)))
        part = t.run(model, arm=target[None, :], speed=speed, data=data)
        require(
            not part["force"][:, -1].any() and model.opt.disableactuator == 1 << t.TEACHER,
            "Teaching actuator enabled",
        )
        require(
            part["gap"].max() < 0.001 and np.abs(part["angle"]).max() <= 0.7, "Grasp or wheel limit"
        )
        mj.mj_forward(model, data)
        trace.append(
            dict(
                sim_s=round(data.time, 4),
                inference_s=times[-1],
                target=target.tolist(),
                handwheel_rad=float(part["angle"][-1]),
                xy_m=data.qpos[:2].tolist(),
                peak_arm_Nm=float(abs(part["force"][:, :6]).max()),
            )
        )
        print(
            f"sim {data.time:.1f}s  inference {times[-1]:.3f}s  measured wheel {trace[-1]['handwheel_rad']:.4f} rad",
            flush=True,
        )
    return dict(
        sim_s=data.time,
        wall_s=perf_counter() - began,
        median_inference_ms=float(1000 * np.median(times)),
        misses_100ms=sum(dt > 0.1 for dt in times),
        trace=trace,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--road", choices=roads.KINDS, default="straight")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ticks", type=int, default=10)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--report", type=Path, default=Path("outputs/policy-trace.json"))
    args = p.parse_args()
    require(1 <= args.ticks <= 150 and 1 <= args.threads <= 12, "Use 1–150 ticks and 1–12 threads")
    torch.set_num_threads(args.threads)
    torch.manual_seed(21)
    bundle = load(args.checkpoint)
    m = t.build(roads.Road(args.road, "eval", args.seed))
    m.vis.quality.offsamples = 0
    with mj.Renderer(m, height=200, width=320) as renderer:
        report = rollout(
            m,
            lambda d: drive.observation(renderer, d),
            lambda image, state: predict(bundle, image, state)[0],
            args.ticks,
        )
    report.update(road=args.road, seed=args.seed)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(
        f"Simulated {report['sim_s']:.2f}s in {report['wall_s']:.2f}s wall time. {report['misses_100ms']} missed 100 ms deadlines."
    )
