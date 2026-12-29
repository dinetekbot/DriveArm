"""Fine-tune SmolVLA on a local DriveArm LeRobot v3 training split."""
import argparse
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path, help="Directory containing meta/info.json and data/")
    parser.add_argument("--output", type=Path, help="New directory for initialization and checkpoints")
    parser.add_argument("--check", action="store_true", help="Validate the dataset only, without CUDA or training")
    args = parser.parse_args()
    data = args.dataset.resolve()
    if not (data / "meta/info.json").is_file() or not (data / "data").is_dir():
        parser.error("Expected a LeRobot dataset. See docs/guides/TRAINING.md.")
    if not args.check and (not args.output or args.output.exists()):
        parser.error("Supply a new --output directory.")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["ACCELERATE_MIXED_PRECISION"] = "no"
    import torch
    import train_colab as trainer

    trainer.DATA = data
    info = json.loads((data / "meta/info.json").read_text())
    counts = dict(frames=info["total_frames"], episodes=info["total_episodes"])
    if args.check:
        trainer.verify(trainer.dataset(), **counts)
        return

    from deployment import select_device
    from cw_recover import TOKEN_FILES, tokenizer_bytes

    select_device(torch, "cuda")
    if not (trainer.BASE / "model.safetensors").is_file():
        parser.error("Run fetch_smolvla.py first. See docs/guides/TRAINING.md.")
    root = args.output.resolve()
    root.mkdir(parents=True)
    trainer.INIT = root / "init"
    trainer.RUN = root / "run"
    trainer.VLM = root / "backbone"
    trainer.VLM.mkdir()
    for name in TOKEN_FILES:
        (trainer.VLM / name).write_bytes(tokenizer_bytes(name))

    torch.manual_seed(trainer.SEED)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    trainer.preflight("cuda", **counts)
    sys.argv = sys.argv[:1]  # Keep wrapper options out of LeRobot's CLI parser.
    trainer.train(4, False, save_every=trainer.STEPS, saves=0)


if __name__ == "__main__":
    main()
