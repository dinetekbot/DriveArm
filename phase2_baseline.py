"""Repeat an original held-out trial without touching Phase 1 results."""

import autonomous as a
import numpy as np
import json
from pathlib import Path

if __name__ == "__main__":
    name = "5000-eval-straight-0.json"
    previous = json.loads((a.OUT / name).read_text())
    a.OUT = Path("outputs/stress/baseline")
    a.OUT.mkdir(parents=True, exist_ok=True)
    a.torch.set_float32_matmul_precision("highest")
    a.torch.backends.cudnn.allow_tf32 = False
    policy = a.load(
        Path("outputs/drivearm-run/checkpoints/005000/pretrained_model"),
        "cuda",
        Path("outputs/smolvlm-fp32"),
    )
    a.trial(5000, policy, a.roads.Road("straight", "eval", 0), False)
    repeat = json.loads((a.OUT / name).read_text())
    assert previous["success"] == repeat["success"] and previous["layout"] == repeat["layout"]
    diff = np.abs(np.array(previous["trace"]) - np.array(repeat["trace"]))
    print("Max trace difference", diff.max(), flush=True)
    np.testing.assert_allclose(previous["trace"], repeat["trace"], rtol=1e-4, atol=1e-5)
