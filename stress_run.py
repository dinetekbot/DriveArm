"""Evaluate only. The policy call has exactly two live inputs."""

from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import os
from time import perf_counter

import cv2
import numpy as np
import torch

import drive
from drivearm_policy import load, predict
from stress import OUT, Course, camera, scene, NAMES, TRACK, BASE, TIRE, t, mj
from stress_suite import suite


def metrics(road, m, q, angles, axles, forces, gaps):
    c = road.case
    xy = q[:, :2]
    w, x, y, z = q[:, 3:7].T
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    left = np.c_[np.cos(yaw), np.sin(yaw)]
    front = np.c_[np.sin(yaw), -np.cos(yaw)]
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    # Evaluate against nearby segments. Find nearest center sample per state in chunks.
    nearest = np.concatenate(
        [
            np.argmin(((block[:, None, :] - road.center) ** 2).sum(2), axis=1)
            for block in np.array_split(xy, 1 + len(xy) // 256)
        ]
    )

    def lateral(points):
        best = np.full(len(points), np.inf)
        for j in (-1, 0):
            i = np.clip(nearest + j, 0, len(road.center) - 2)
            edge = road.center[i + 1] - road.center[i]
            delta = points - road.center[i]
            f = np.clip((delta * edge).sum(1) / (edge**2).sum(1), 0, 1)
            best = np.minimum(best, np.linalg.norm(delta - f[:, None] * edge, axis=1))
        return best

    err = lateral(xy)
    heading = np.degrees(
        np.arctan2(np.sin(yaw - road.yaw[nearest]), np.cos(yaw - road.yaw[nearest]))
    )
    centers = []
    footprints = []
    # Process one tire at a time, using exact nearest-segment distances for corners.
    for i, (side, end) in enumerate(t.vehicle.CORNERS.values()):
        center = xy + side * TRACK / 2 * left - end * BASE * c.wheelbase / 2 * front
        centers.append(road.width - abs(road.lateral(center)))
        pose = axles[:, i, :2]
        axis = axles[:, i, 2:]
        along = axis[:, ::-1] * [1, -1]
        corners = np.stack(
            [pose + a * 0.038 * axis + b * TIRE * along for a in (-1, 1) for b in (-1, 1)]
        )
        footprints.append(
            road.width - abs(road.lateral(corners.reshape(-1, 2))).reshape(4, -1).max(0)
        )

    def lane(v):
        array = np.array(v)
        inside = array.min(axis=0) > 0
        hits = np.flatnonzero(~inside)
        i = hits[0] if len(hits) else len(xy) - 1
        return dict(
            clearance_m=float(array.min()),
            compliance=float(inside.mean()),
            exit_s=float(i * t.DT) if len(hits) else None,
            tire=NAMES[array[:, i].argmin()] if len(hits) else None,
            clean_m=float(distance[i]),
        )

    tire = lane(footprints)
    recover = None
    if c.heading or c.offset:
        window = round(1 / t.DT)
        good = (err <= 0.08) & (abs(heading) <= 4)
        if len(good) >= window:
            hold = np.convolve(good.astype(float), np.ones(window), mode="valid")
            starts = np.flatnonzero(hold >= window)
            if len(starts):
                j = int(starts[0])
                recover = dict(
                    time_s=j * t.DT,
                    distance_m=float(distance[j]),
                    before_exit=tire["exit_s"] is None or (j + window - 1) * t.DT < tire["exit_s"],
                )
    ids = np.flatnonzero(m.jnt_limited)
    joint = q[:, m.jnt_qposadr[ids]]
    margin = np.minimum(joint - m.jnt_range[ids, 0], m.jnt_range[ids, 1] - joint)
    turns = np.diff(angles[:: t.HOLD])
    changes = np.sign(turns[abs(turns) > 0.003])
    return dict(
        footprint=tire,
        center=lane(centers),
        recovery=recover,
        travel_m=float(distance[-1]),
        mae_m=float(err.mean()),
        peak_m=float(err.max()),
        heading_mae_deg=float(abs(heading).mean()),
        heading_peak_deg=float(abs(heading).max()),
        gap_mm=float(max(gaps) * 1000),
        joint_margin_rad=float(margin.min()),
        joint_violations=int((margin < 0).sum()),
        peak_Nm=abs(forces[:, :6]).max(0).tolist(),
        teacher_Nm=float(abs(forces[:, -1]).max()),
        reversals=int((np.diff(changes) != 0).sum()),
        rms_rad_s=float(np.sqrt(np.mean((np.diff(angles) / t.DT) ** 2))),
        wheel_peak_rad=float(abs(angles).max()),
    )


def evaluate(c, policy, *, checkpoint=5000, v2_sha256=None):
    road, m, d = scene(c)
    torch.manual_seed(21)
    frames = int(np.ceil((c.length / c.speed + 2.5) * 10))
    q = np.empty((frames * t.HOLD + 1, m.nq))
    angles = np.empty(len(q))
    gaps = np.empty(len(q))
    axles = np.empty((len(q), 4, 4))
    forces = np.zeros((len(q), m.nu))
    tires = [d.geom("rubber_" + k) for k in NAMES]
    images, ms, trace = [], [], []
    warnings = 0
    status = "timeout"
    start = perf_counter()
    n = 0

    def record(i):
        q[i] = d.qpos
        gaps[i] = np.linalg.norm(d.site("hand_site").xpos - d.site("peg_site").xpos)
        angles[i] = d.sensor("angle").data[0]
        for j, g in enumerate(tires):
            axles[i, j, :2] = g.xpos[:2]
            axles[i, j, 2:] = g.xmat.reshape(3, 3)[:2, 2]

    record(0)
    with mj.Renderer(m, height=200, width=320, max_geom=10000) as renderer:
        for tick in range(frames):
            rgb = drive.observation(renderer, d)
            rgb = camera(rgb, c)
            if not os.getenv("DRIVEARM_METRICS_ONLY"):
                images.append(cv2.imencode(".png", rgb[:, :, ::-1])[1])
            image = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float() / 255
            state = torch.tensor(d.qpos[7:13], dtype=torch.float32)
            before = d.time
            torch.cuda.synchronize()
            now = perf_counter()
            target = predict(policy, image, state)[0]
            torch.cuda.synchronize()
            ms.append(1000 * (perf_counter() - now))
            assert d.time == before and m.opt.disableactuator == 1 << t.TEACHER
            if not np.all(
                (target >= m.actuator_ctrlrange[:6, 0]) & (target <= m.actuator_ctrlrange[:6, 1])
            ):
                status = "target-limit"
                break
            for _ in range(t.HOLD):
                # The same physical linkage and propulsion ramp as teaching.run.
                d.ctrl[:6] = target
                t.vehicle.drive(d, d.ctrl[0], min(c.speed, 0.9 * t.DT * (n + 1)))
                mj.mj_step(m, d)
                forces[n] = d.actuator_force
                n += 1
                mj.mj_forward(m, d)
                record(n)
            warnings = int(sum(d.warning.number))
            if (
                warnings
                or not np.isfinite(d.qvel).all()
                or not np.isfinite(q[n]).all()
                or abs(d.time - t.DT * n) > 1e-8
                or np.any(forces[n - t.HOLD : n, -1])
            ):
                status = "unstable"
                break
            s, e = road.locate(d.qpos[:2])
            trace.append([d.time, s, e, angles[n], *target.tolist()])
            if max(gaps[n - t.HOLD : n + 1]) >= 0.001 or max(abs(angles[n - t.HOLD : n + 1])) > 0.7:
                status = "physics-stop"
                break
            if abs(e) > road.width + 0.45:
                status = "off-road"
                break
            if s >= c.length:
                status = "finish"
                break
    elapsed = perf_counter() - start
    if not n:
        raise RuntimeError(f"No valid control interval for {c.name}")
    r = metrics(road, m, q[: n + 1], angles[: n + 1], axles[: n + 1], forces[:n], gaps[: n + 1])
    failure = (
        status
        if status in ("physics-stop", "target-limit", "unstable")
        else (
            "joint-limit"
            if r["joint_violations"]
            else (
                "lane-exit"
                if r["footprint"]["exit_s"] is not None
                else "completed" if status == "finish" else status
            )
        )
    )
    result = dict(
        config=asdict(c),
        layout=road.id,
        checkpoint=checkpoint,
        status=status,
        outcome=failure,
        sim_s=n * t.DT,
        wall_s=elapsed,
        warnings=warnings,
        median_ms=float(np.median(ms)),
        p95_ms=float(np.percentile(ms, 95)),
        latency_ms=ms,
        trace=trace,
        **r,
    )
    if v2_sha256 is not None:
        result["v2_sha256"] = v2_sha256
    elif c.level == 0 and c.name == "baseline":
        previous = json.loads(Path("outputs/autonomy/5000-eval-straight-0.json").read_text())
        np.testing.assert_allclose(trace, previous["trace"], rtol=1e-4, atol=1e-5)
    if images:
        np.savez(
            OUT / (c.name + ".npz"),
            q=q[: n + 1 : 25],
            png=np.concatenate(images),
            ends=np.cumsum([len(i) for i in images]),
        )
    (OUT / (c.name + ".json")).write_text(json.dumps(result, allow_nan=False))
    print(
        c.name,
        failure,
        round(r["footprint"]["clearance_m"], 3),
        r["recovery"],
        round(elapsed, 1),
        flush=True,
    )
    if status == "unstable":
        raise RuntimeError("Simulation warning, stopping")


def main(cases, tag):
    OUT.mkdir(exist_ok=True, parents=True)
    known = json.loads(Path("train_layouts.json").read_text())
    plan = []
    for c in cases:
        road = Course(c)
        if road.id in known:
            raise ValueError("Training leakage")
        plan.append(
            dict(
                config=asdict(c),
                layout=road.id,
                width_m=2 * road.width,
                max_curvature=road.curvature,
                mechanical_limit=road.max_k,
            )
        )
    manifest = OUT / f"{tag}-manifest.json"
    obj = dict(
        split="evaluation only", checkpoint=5000, torch_seed=21, frequency=10, scenarios=plan
    )
    if os.getenv("DRIVEARM_METRICS_ONLY"):
        lock = json.loads(Path("v1-benchmark-lock.json").read_text())
        if obj != lock["plan"] or any(x["layout"] in lock["train_layouts"] for x in plan):
            raise ValueError("Screen does not match frozen evaluation protocol")
    if manifest.exists():
        assert json.loads(manifest.read_text()) == obj
    else:
        manifest.write_text(json.dumps(obj, indent=2))
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    policy = load(
        Path("outputs/drivearm-run/checkpoints/005000/pretrained_model"),
        "cuda",
        Path("outputs/smolvlm-fp32"),
    )
    assert all(p.dtype == torch.float32 for p in policy[0].parameters())
    for c in cases:
        path = OUT / (c.name + ".json")
        if path.exists():
            assert json.loads(path.read_text())["config"] == asdict(c)
            continue
        if int(subprocess.check_output(["du", "-sB1", "."]).split()[0]) > 39 * 2**30:
            raise RuntimeError("Storage reserve reached")
        evaluate(c, policy)


if __name__ == "__main__":
    if sys.argv[1] == "expand":
        from stress_suite import expansion

        subset = expansion()
        if subset:
            main(subset, "expand")
        else:
            print("No individual pass/fail brackets available")
    elif sys.argv[1] == "pilot":
        bank = {c.name: c for c in suite()}
        main([bank[name] for name in ("control", "long15", "bends", "offset-plus10",
                                      "dim", "mass10")], "pilot")
    elif sys.argv[1] == "screen":
        main(suite(), "screen")
    else:
        raise ValueError("Choose pilot, screen or expand")
