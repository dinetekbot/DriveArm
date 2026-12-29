"""Notebook helpers. No platform credentials or upload clients."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import zipfile


def stream(argv, log):
    """Show subprocess output in Jupyter and persist each complete line."""
    with log.open("a", encoding="utf8", buffering=1) as dest:
        process = subprocess.Popen(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            bufsize=1,
        )
        try:
            for line in process.stdout:
                if "it/s]" in line or "s/step]" in line:
                    continue
                print(line, end="", flush=True)
                dest.write(line)
                if line.startswith(("step ", "Recovery ready", "Segment complete")):
                    dest.flush()
                    os.fsync(dest.fileno())
            if process.wait():
                raise RuntimeError(
                    f"Training stopped. Inspect {log} and the last complete recovery ZIP."
                )
        finally:
            process.stdout.close()
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def latest(backup, supplied=""):
    candidates = [Path(supplied)] if supplied else list(backup.glob("resume-*.zip"))
    if not candidates:
        raise FileNotFoundError("No saved checkpoint. Do not restart unless you intend a new run.")

    def step(p):
        if p.is_dir():
            value = json.loads((p / "training_state/training_step.json").read_text())["step"]
        else:
            with zipfile.ZipFile(p) as z:
                value = json.loads(z.read("training_state/training_step.json"))["step"]
        if type(value) is not int or not 0 < value <= 5000:
            raise ValueError("Invalid training step")
        return value

    return max(candidates, key=step)


def verify_storage(folder):
    folder.mkdir(exist_ok=True, parents=True)
    import tempfile

    with tempfile.NamedTemporaryFile(dir=folder) as probe:
        probe.write(b"DriveArm")
        probe.flush()
        os.fsync(probe.fileno())
        if Path(probe.name).read_bytes() != b"DriveArm":
            raise OSError("Recovery storage readback failed")


def extract_dataset(path, root, digest):
    """Kaggle may automatically expand an uploaded ZIP. Validate both forms."""
    path = Path(path)
    if path.is_file():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Unexpected dataset ZIP")
        with zipfile.ZipFile(path) as z:
            z.extractall(root)
    elif path.is_dir():
        from shutil import copyfile

        for name, expected in digest.items():
            src = path / name
            if hashlib.sha256(src.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Dataset mismatch in {name}")
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            copyfile(src, root / name)
    else:
        raise FileNotFoundError(
            "Set DATASET to the private ZIP or directory containing meta/ and data/"
        )
