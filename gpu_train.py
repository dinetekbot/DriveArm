"""Persistent FP32 run. Keep native checkpoints without archive duplication."""
import argparse
import json
from pathlib import Path
import subprocess

import torch

import train_colab as tc


def check_budget(saves):
    used = int(subprocess.check_output(["du", "-sB1", "."]).split()[0])
    if used + (saves * 2.55 + 1) * 2**30 > 40 * 2**30:
        raise RuntimeError("Insufficient space under 40 GiB. Preserve all existing checkpoints.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["new", "resume"])
    args = parser.parse_args()
    folder = tc.RUN / "checkpoints"
    start, resume = 0, None
    if args.mode == "resume":
        resume = (folder / "last").resolve(strict=True)
        if resume.parent != folder.resolve():
            raise ValueError("Expected a native checkpoint in this run")
        start = json.loads((resume / "training_state/training_step.json").read_text())["step"]
        assert start == int(resume.name) and 0 < start < tc.STEPS and start % 500 == 0
    if any((folder / f"{i:06d}").exists() for i in range(start + 500, tc.STEPS + 1, 500)):
        raise RuntimeError("Checkpoint path already exists. Inspect before continuing.")
    check_budget((tc.STEPS - start) // 500)
    save = tc.official.save_checkpoint

    def guarded_save(*args, **kwargs):
        check_budget(1)
        return save(*args, **kwargs)

    tc.official.save_checkpoint = guarded_save
    torch.manual_seed(tc.SEED)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    tc.train(4, False, resume=resume, save_every=500, saves=0)


if __name__ == "__main__":
    main()
