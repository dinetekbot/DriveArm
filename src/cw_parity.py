"""Offline GPU comparison of original and private portable release, with matched noise."""

import base64
import gc
import json
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from drivearm_policy import load, predict
from v2_protocol import digest

ROOT = Path("outputs/cw-policy")
VLM = Path("outputs/smolvlm-fp32")
ORIGINAL = Path("outputs/v2-run/checkpoints/007500/pretrained_model")


def infer(folder, samples):
    bundle = load(folder, "cuda", VLM)
    if not all(x.dtype == torch.float32 for x in bundle[0].parameters()):
        raise ValueError("Unexpected dtype")
    torch.manual_seed(21)
    result = []
    times = []
    for i in range(145):
        if i not in samples:
            # Advance the same CUDA noise stream without computing an action.
            bundle[0].model.sample_noise((1, 50, 32), "cuda")
            continue
        x = samples[i]
        png = np.frombuffer(base64.b64decode(x["rgb"], validate=True), np.uint8)
        image = cv2.imdecode(png, cv2.IMREAD_COLOR)[:, :, ::-1].copy()
        state = torch.tensor(x["q"], dtype=torch.float32)
        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255
        torch.cuda.synchronize()
        start = perf_counter()
        result.append(predict(bundle, image, state))
        torch.cuda.synchronize()
        times.append(round(1000 * (perf_counter() - start), 2))
    print(folder.name, "ms", times, flush=True)
    return np.asarray(result)


def main():
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    samples = {s["step"]: s for s in map(json.loads, sys.stdin)}
    if sorted(samples) != [0, 36, 72, 108, 144]:
        raise ValueError("Wrong observations")
    trace = json.loads(Path("outputs/v2-results/dev-7500/control.json").read_text())
    if digest(ROOT / "hub/model.safetensors") != trace["v2_sha256"]:
        raise ValueError("Model mismatch")
    original = infer(ORIGINAL, samples)
    gc.collect()
    torch.cuda.empty_cache()
    staged = infer(ROOT / "hub", samples)
    ref = np.array(trace["trace"])[sorted(samples), 4:]
    print(
        "max chunk delta",
        np.max(abs(original - staged)),
        "max first action vs archive",
        np.max(abs(original[:, 0] - ref)),
    )
    np.testing.assert_allclose(original, staged, atol=1e-6, rtol=0)
    np.testing.assert_allclose(original[:, 0], ref, atol=1e-5, rtol=0)
    print("Parity verified", original.shape)


if __name__ == "__main__":
    main()
