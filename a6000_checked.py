"""Two-process, bounded FP32 baseline using DriveArm's official LeRobot trainer."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import train_colab as tc

ROOT = Path("outputs/a6000-fp32")
STEP = 60


def main(mode):
    assert mode in ("measure", "recover") and torch.cuda.is_available()
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(tc.SEED)
    tc.RUN = ROOT
    resumed = mode == "recover"
    folder = ROOT / "checkpoints" / f"{STEP:06d}"
    update = tc.official.update_policy
    clock = []
    reference = ROOT / "reference.json"
    inputs = ROOT / "reference.pt"
    calls = 0

    def timed(metrics, policy, batch, optimizer, *args, **kwargs):
        nonlocal calls
        calls += 1
        step = metrics.steps + 1
        if calls > (1 if resumed else STEP + 1) or step != calls + (STEP if resumed else 0):
            raise RuntimeError("Exceeded benchmark bounds or wrong recovery step")
        if calls == 1:
            assert batch[tc.STATE].shape[0] == 4 and batch[tc.STATE].shape[-1] == 6
            assert all(p.dtype == torch.float32 for p in policy.parameters())
            assert kwargs["accelerator"].mixed_precision == "no"
        if step == STEP + 1:
            if resumed:
                batch = torch.load(inputs, weights_only=True)
            else:
                torch.save(dict(batch), inputs)
            torch.manual_seed(21)
        result = update(metrics, policy, batch, optimizer, *args, **kwargs)
        torch.cuda.synchronize()
        if 10 <= step <= STEP:
            clock.append(time.perf_counter())
        if step == STEP:
            dt = np.diff(clock)
            print("BASELINE", json.dumps(dict(mean_s=dt.mean(), p95_s=np.percentile(dt, 95),
                  steps_s=1/dt.mean(), peak_GiB=torch.cuda.max_memory_allocated()/2**30,
                  reserved_GiB=torch.cuda.max_memory_reserved()/2**30)), flush=True)
        if step == STEP + 1:
            v = metrics.to_dict(use_avg=False)
            info = {k: float(v[k]) for k in ("loss", "lr", "grad_norm")}
            state = optimizer.state_dict()["state"]
            assert state and all(int(s["step"]) == step for s in state.values())
            assert all(np.isfinite(list(info.values())))
            probe = torch.cat([p.detach().flatten()[:32] for p in policy.parameters()
                               if p.requires_grad]).cpu()
            if resumed:
                target = json.loads(reference.read_text())
                np.testing.assert_allclose(list(info.values()), [target[k] for k in info],
                                           rtol=1e-4, atol=1e-9)
                torch.testing.assert_close(probe, torch.load(ROOT/"parameters.pt", weights_only=True),
                                           rtol=1e-4, atol=1e-6)
                print("RECOVERY PASS", step, info, "Adam states", len(state), flush=True)
            else:
                reference.write_text(json.dumps(info))
                torch.save(probe, ROOT/"parameters.pt")
                print("REFERENCE", info, "save + next update seconds", time.perf_counter()-clock[-1])
            raise tc.SavedSegment
        return result

    tc.official.update_policy = timed
    tc.train(4, False, resume=folder if resumed else None, save_every=STEP, saves=0)
    assert calls == (1 if resumed else STEP + 1)


if __name__ == "__main__":
    main(sys.argv[1])
