"""One-way observation tap. No network access, commands or credentials."""

import argparse
import base64
import json
import sys
import uuid
from pathlib import Path

import cv2
import numpy as np

SHA = "213b4c4475310c2bb908a514539834ca138c5e7faafdf0e5c3a80a3c36235e7e"
PREFIX = "DRIVEARM1 "


def packet(rgb, d, mode):
    if rgb.shape != (200, 320, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected road RGB")
    ok, png = cv2.imencode(".png", rgb[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise RuntimeError("PNG encoding")
    return dict(
        mode=mode,
        step=int(round(d.time * 10)),
        sim=float(d.time),
        q=d.qpos[7:13].tolist(),
        v=d.qvel[6:12].tolist(),
        wheel=float(d.sensor("angle").data[0]),
        rgb=base64.b64encode(png).decode("ascii"),
    )


def emit(obj):
    print(PREFIX + json.dumps(obj, allow_nan=False, separators=(",", ":")), flush=True)


def autonomous(name):
    if not __debug__:
        raise RuntimeError("Checkpoint checks require Python assertions")
    import torch

    import stress_run as run
    from stress_suite import suite
    from v2_protocol import digest, read

    case = next(c for c in suite() if c.name == name)
    old = read(Path("outputs/v2-results/dev-7500") / (name + ".json"))
    assert old["v2_sha256"] == SHA and old["checkpoint"] == 7500 and __debug__
    cp = Path("outputs/v2-run/checkpoints/007500")
    for key, expected in read(Path("logs/v2-verified-007500.json"))["sha256"].items():
        if key.startswith("pretrained_model/"):
            assert digest(cp / key) == expected
    assert digest(cp / "pretrained_model/model.safetensors") == SHA
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    bundle = run.load(cp / "pretrained_model", "cuda", Path("outputs/smolvlm-fp32"))
    assert all(p.dtype == torch.float32 for p in bundle[0].parameters())
    # Reuse the benchmark's exact scene, per-case seed, policy and physical loop.
    run.OUT = Path("outputs/cw-validation") / uuid.uuid4().hex
    run.OUT.mkdir(parents=True)
    run.evaluate(
        case,
        bundle,
        checkpoint=7500,
        v2_sha256=SHA,
        observer=lambda rgb, d: emit(packet(rgb, d, "V2-7500")),
    )
    result = read(run.OUT / (name + ".json"))
    assert result["config"] == old["config"] and result["layout"] == old["layout"]
    assert result["outcome"] == old["outcome"] and not result["teacher_Nm"]
    assert (
        not result["warnings"]
        and not result["joint_violations"]
        and result["gap_mm"] < 1
    )
    np.testing.assert_allclose(result["trace"], old["trace"], rtol=0, atol=1e-5)
    emit(
        dict(
            done=True,
            mode="V2-7500",
            sha=SHA,
            case=name,
            frames=len(result["trace"]),
            max_error=float(np.max(np.abs(np.subtract(result["trace"], old["trace"])))),
            **{
                k: result[k]
                for k in (
                    "outcome",
                    "gap_mm",
                    "teacher_Nm",
                    "mae_m",
                    "sim_s",
                    "footprint",
                )
            },
        )
    )


def human():
    import drive
    from teaching import ARM

    original = drive.Episode.tick

    def tick(ep, road, *args, **kw):
        if ep.m.opt.disableactuator != 1 << ARM:
            raise RuntimeError("Teaching arm enabled")
        emit(packet(road, ep.d, "human"))
        result = original(ep, road, *args, **kw)
        if np.any(ep.d.actuator_force[:6]):
            raise RuntimeError("Arm force")
        return result

    drive.Episode.tick = tick
    try:
        drive.main()
    finally:
        drive.Episode.tick = original


if __name__ == "__main__":
    cv2.setNumThreads(1)
    if sys.argv[1:2] == ["human"]:
        sys.argv.pop(1)
        human()
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--case", default="control")
        autonomous(parser.parse_args().case)
