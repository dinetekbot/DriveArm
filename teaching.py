"""Issue 13. Backdrive the SO-101 and reproduce its motion from a fresh reset."""

import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

import vehicle

DT = 0.002
HOLD = 50
N = 6000
TORQUE = 0.45
MAX_SPEED = 0.60
ARM, TEACHER = 1, 2
PROFILES = ("sweep", "bends")


def build(road=None):
    """Compile an experimental variant in memory, leaving the roadster XML unchanged."""
    path = vehicle.build()
    root = ET.parse(path).getroot()
    if road is not None:
        world = root.find("worldbody")
        for geom in world.findall("geom[@group='2']"):
            world.remove(geom)
        road.draw(world)
    root.find("compiler").set("assetdir", str(path.parent.resolve() / "assets"))
    actuators = root.find("actuator")
    for motor in list(actuators)[:6]:
        motor.set("group", str(ARM))
    ET.SubElement(
        actuators,
        "motor",
        name="teacher",
        joint="steering",
        group=str(TEACHER),
        ctrlrange=f"{-TORQUE} {TORQUE}",
        forcerange=f"{-TORQUE} {TORQUE}",
    )
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    m.opt.disableactuator = 1 << TEACHER
    if (
        m.opt.timestep != DT
        or m.nu != 11
        or m.joint("steering").qposadr[0] != 13
        or not np.array_equal(m.actuator_group, [1] * 6 + [0] * 4 + [2])
        or not np.array_equal(m.actuator_trnid[:6, 0], np.arange(1, 7))
        or any(not m.joint(i).name.endswith(f"___{i}") for i in range(1, 7))
    ):
        raise ValueError("Roadster joint layout or timestep changed")
    return m


def reference(profile):
    t = np.arange(N) * DT
    if profile == "sweep":
        return 0.26 * np.sin(2 * np.pi * np.clip(t - 1, 0, 10) / 5)
    if profile == "bends":
        # Asymmetric smooth changes with holds and reversals.
        times = np.array([0, 1, 2.5, 4, 6, 7, 8.5, 10, 11, 12])
        levels = np.array([0, 0, -0.24, -0.24, 0.29, 0.29, -0.14, -0.14, 0, 0])
        k = np.searchsorted(times, t, side="right") - 1
        u = (t - times[k]) / (times[k + 1] - times[k])
        return levels[k] + (levels[k + 1] - levels[k]) * (1 - np.cos(np.pi * u)) / 2
    raise ValueError(profile)


def run(m, *, wheel=None, arm=None, speed=None, data=None, max_speed=MAX_SPEED, capture_tires=False,
        preview=None, arm_hold=HOLD):
    """Exactly one input. Capture state at t and force over [t,t+DT)."""
    if (wheel is None) == (arm is None):
        raise ValueError("Select exactly one driver")
    teach = wheel is not None
    if arm_hold not in (1, HOLD):
        raise ValueError("Expected 10 Hz targets or an expanded per-step schedule")
    n = len(wheel) if teach else len(arm) * arm_hold
    if n < HOLD or n % HOLD:
        raise ValueError("Expected complete control intervals")
    if speed is None:
        speed = 0.45 * np.clip(2 * (np.arange(n) * DT - 1.5), 0, 1)
    if speed.shape != (n,) or not np.all((speed >= 0) & (speed <= min(max_speed, 0.75))):
        raise ValueError("Invalid propulsion schedule")
    if teach:
        if wheel.shape != (n,) or not np.isfinite(wheel).all() or np.max(abs(wheel)) > 0.32:
            raise ValueError("Invalid teaching reference")
    elif (
        arm.shape != (n // arm_hold, 6)
        or not np.isfinite(arm).all()
        or np.any(arm < m.actuator_ctrlrange[:6, 0])
        or np.any(arm > m.actuator_ctrlrange[:6, 1])
    ):
        raise ValueError("Invalid reproduction targets")
    m.opt.disableactuator = 1 << (ARM if teach else TEACHER)
    d = mj.MjData(m) if data is None else data
    start = d.time
    q = np.empty((n + 1, m.nq))
    v = np.empty((n + 1, m.nv))
    ctrl = np.empty((n, m.nu))
    force = np.empty_like(ctrl)
    gap = np.empty(n + 1)
    angle = np.empty(n + 1)
    extra = {}
    if capture_tires:
        tires = [d.geom("rubber_" + name) for name in vehicle.CORNERS]
        extra["tire_pose"] = np.empty((n + 1, len(tires), 4))
    hinge = d.joint("steering")
    for i in range(n + 1):
        mj.mj_forward(m, d)
        q[i], v[i] = d.qpos, d.qvel
        if capture_tires:
            for j, geom in enumerate(tires):
                extra["tire_pose"][i, j, :2] = geom.xpos[:2]
                extra["tire_pose"][i, j, 2:] = geom.xmat.reshape(3, 3)[:2, 2]
        gap[i] = np.linalg.norm(d.site("hand_site").xpos - d.site("peg_site").xpos)
        angle[i] = d.sensor("angle").data[0]
        if preview is not None and i % HOLD == 0:
            preview(i, q[i].copy(), angle[i])
        if i == n:
            break
        if teach:
            torque = 4 * (wheel[i] - angle[i]) - 0.32 * hinge.qvel[0]
            d.ctrl[-1] = np.clip(torque, -TORQUE, TORQUE)
        else:
            d.ctrl[:6] = arm[i // arm_hold]
        vehicle.drive(d, d.ctrl[0], speed[i])
        ctrl[i] = d.ctrl
        mj.mj_step(m, d)
        force[i] = d.actuator_force
    inactive = force[:, :6] if teach else force[:, -1]
    if np.any(inactive) or np.max(abs(force[:, -1])) > TORQUE:
        raise RuntimeError("Actuator isolation failure")
    if (
        not all(np.isfinite(a).all() for a in (q, v, force, gap))
        or abs(d.time - start - n * DT) > 1e-8
    ):
        raise RuntimeError("Invalid simulation")
    return dict(
        time=start + np.arange(n + 1) * DT,
        propulsion=speed,
        qpos=q,
        qvel=v,
        arm_q=q[:, 7:13],
        arm_dq=v[:, 6:12],
        angle=angle,
        gap=gap,
        ctrl=ctrl,
        force=force,
        **extra,
    )


def delay_ms(a, b):
    """Signed minimum-RMS lag on a common interior window. Positive means b lags."""
    half = min(125, len(a) // 4)
    ref = a[half:-half]
    errors = [np.mean((ref - b[i : i + len(ref)]) ** 2) for i in range(2 * half + 1)]
    return float((np.argmin(errors) - half) * DT * 1000)


def metrics(m, base, r):
    q = r["qpos"]
    ids = np.flatnonzero(m.jnt_limited)
    joint = q[:, m.jnt_qposadr[ids]]
    lo, hi = m.jnt_range[ids].T
    margin = np.minimum(joint - lo, hi - joint)
    err = abs(r["angle"] - base["angle"])
    xy = q[:, :2]
    dist = np.linalg.norm(xy - base["qpos"][:, :2], axis=1)
    return dict(
        wheel_mae_rad=err.mean(),
        peak_rad=err.max(),
        lag_ms=delay_ms(base["angle"], r["angle"]),
        wheel_range_rad=[r["angle"].min(), r["angle"].max()],
        arm_mae_rad=abs(r["arm_q"] - base["arm_q"]).mean(axis=0).tolist(),
        gap_mm=1000 * r["gap"].max(),
        limit_violations=int((margin < 0).sum()),
        min_margin_rad=margin.min(),
        peak_teacher_Nm=abs(r["force"][:, -1]).max(),
        peak_arm_Nm=abs(r["force"][:, :6]).max(),
        path_m=np.linalg.norm(np.diff(xy, axis=0), axis=1).sum(),
        xy_end_m=xy[-1].tolist(),
        xy_rms_mm=1000 * np.sqrt(np.mean(dist**2)),
        xy_peak_mm=1000 * dist.max(),
        xy_end_mm=1000 * dist[-1],
    )


def experiment(m, profile):
    ref = reference(profile)
    base = run(m, wheel=ref)
    base["reference"] = ref
    results, stats = reproduce(m, base)
    stats["teach"].update(
        reference_mae_rad=abs(base["angle"][:-1] - ref).mean(),
        reference_lag_ms=delay_ms(ref, base["angle"][:-1]),
    )
    return results, stats


def calibration_error(error, delayed):
    """Attribute wheel response to the preceding command, offline only."""
    if delayed:
        # Shift 25 physics samples (50 ms). Extend the last measured error
        # at the boundary, never wrap future errors to the first command.
        error = np.pad(error[HOLD // 2:], (0, HOLD // 2), mode="edge")
    return error[:-1].reshape(-1, HOLD).mean(axis=1)


def reproduce(m, base, *, max_speed=MAX_SPEED, delayed=False):
    """Reconstruct active controls from measured future poses, including human drives."""
    results = {"teach": base}
    # Measured state at the right endpoint of each 100 ms interval.
    targets = base["arm_q"][HOLD::HOLD].copy()
    results["direct"] = run(m, arm=targets, speed=base["propulsion"], max_speed=max_speed)
    # Offline iterative learning control. Fit the signed shoulder / wheel ratio
    # from this teaching run, then compensate the preceding replay's mean error.
    angle = base["angle"]
    gain = (
        float(angle @ base["arm_q"][:, 0] / (angle @ angle)) if np.max(abs(angle)) > 0.01 else 0.0
    )
    previous = results["direct"]
    for _ in range(5 if delayed else 2):
        error = calibration_error(angle - previous["angle"], delayed)
        targets[:, 0] = np.clip(targets[:, 0] + 0.85 * gain * error, -0.11, 0.11)
        previous = run(m, arm=targets, speed=base["propulsion"], max_speed=max_speed)
    results["corrected"] = previous
    stats = {key: metrics(m, base, r) for key, r in results.items()}
    stats["teach"]["shoulder_ratio"] = gain
    return results, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/teaching"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    m = build()
    for profile in PROFILES:
        runs, stats = experiment(m, profile)
        for mode, r in runs.items():
            np.savez_compressed(args.output / f"{profile}-{mode}.npz", **r)
        report = json.dumps(stats, indent=2, allow_nan=False)
        (args.output / f"{profile}.json").write_text(report + "\n")
        print(profile, report)


if __name__ == "__main__":
    main()
