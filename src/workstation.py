"""Run the existing notebook stages from a private Linux working directory."""
import argparse
import fcntl
import os
from pathlib import Path
import sys

import recovery

DIGEST = "d23ec3e1ebf2ecb9e38df8a1f526e5d6401b4d75b475b781bffa2763264ce792"


def commands(stage, backup):
    if stage == "prepare":
        return [
            ["fetch_smolvla.py"],
            ["train_colab.py", "prepare"],
            ["benchmark_smolvla.py", "--device", "cuda", "--dataset", "train", "--threads", "2"],
        ]
    if stage == "smoke":
        return [["train_colab.py", "smoke", "--batch", "4"]]
    if stage == "export":
        return [["train_colab.py", "check", "--resume", str(recovery.latest(backup))]]
    cmd = ["train_colab.py", "train", "--batch", "4", "--backup", str(backup),
           "--save-every", "250", "--saves", "1"]
    if stage == "resume":
        cmd += ["--resume", str(recovery.latest(backup))]
    elif stage != "new" or any(backup.glob("resume-*.zip")) or Path("outputs/drivearm-run").exists():
        raise RuntimeError("Refusing a fresh run. Check the existing run and resume.")
    return [cmd]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "smoke", "resume", "new", "export"])
    parser.add_argument("--gpu", required=True, help="Owner-approved NVIDIA GPU UUID")
    args = parser.parse_args()
    if not args.gpu.startswith("GPU-") or "," in args.gpu or len(args.gpu) != 40:
        parser.error("Specify one full GPU UUID from nvidia-smi -L")
    if os.getenv("CUDA_VISIBLE_DEVICES", args.gpu) != args.gpu:
        parser.error("Existing GPU restriction differs. Ask the owner before proceeding.")
    if sys.prefix == sys.base_prefix or Path.cwd() != Path(__file__).resolve().parents[1]:
        parser.error("Use the private project directory and its virtual environment")
    os.umask(0o077)
    os.environ.update(CUDA_VISIBLE_DEVICES=args.gpu, OMP_NUM_THREADS="2",
                      HF_HOME=str(Path("hf-cache").resolve()), HF_HUB_DISABLE_TELEMETRY="1",
                      WANDB_DISABLED="true", ACCELERATE_MIXED_PRECISION="no")
    backup = Path("recovery").resolve()
    recovery.verify_storage(backup)
    with (backup / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = commands(args.stage, backup)
        recovery.extract_dataset("DriveArm-Dataset.zip", Path("train"), DIGEST)
        for cmd in plan:
            recovery.stream([sys.executable, "-u", str(Path(__file__).with_name(cmd[0])), *cmd[1:]], backup / "training.log")


if __name__ == "__main__":
    main()
