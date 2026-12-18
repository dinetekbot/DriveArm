"""Rebuild the two private Colab files from a verified DriveArm training root."""

import hashlib
import json
from pathlib import Path
import zipfile

from policy_data import FEATURES, JOINTS, require

OUT = Path("outputs")
ROOT = OUT / "lerobot/right-v2-01/train"
ARCHIVE = OUT / "DriveArm-Dataset.zip"
NOTEBOOK = OUT / "DriveArm-Training.ipynb"
FILES = (
    "meta/info.json",
    "meta/stats.json",
    "meta/tasks.parquet",
    "meta/episodes/chunk-000/file-000.parquet",
    "data/chunk-000/file-000.parquet",
)
SCRIPTS = (
    "requirements-colab.txt",
    "train_colab.py",
    "drivearm_policy.py",
    "policy_data.py",
    "benchmark_smolvla.py",
    "fetch_smolvla.py",
)


def archive():
    import pyarrow.parquet as pq

    meta = json.loads((ROOT / "meta/info.json").read_text())
    allowed = set(FEATURES) | {"timestamp", "frame_index", "episode_index", "task_index", "index"}
    require(
        set(meta["features"]) == allowed and set(pq.read_schema(ROOT / FILES[-1]).names) == allowed,
        "Unexpected fields",
    )
    for k in ("action", "observation.state"):
        require(meta["features"][k]["names"] == JOINTS, "Joint order changed")
    manifest = json.loads((ROOT.parent / "manifest.json").read_text())
    entries = [e for group in manifest["groups"].values() for e in group["episodes"]]
    require(
        len(entries) == 24
        and {e["episode"] for e in entries} == set(range(24))
        and all(e["accepted"] and e["split"] == "train" for e in entries)
        and sum(e["frames"] for e in entries) == meta["total_frames"] == 3565,
        "Expected 24 validated training drives",
    )
    require(
        {str(p.relative_to(ROOT)) for p in ROOT.rglob("*") if p.is_file()} == set(FILES),
        "Unexpected dataset contents",
    )
    with zipfile.ZipFile(ARCHIVE, "w", zipfile.ZIP_DEFLATED) as z:
        for name in FILES:
            p = ROOT / name
            require(not p.is_symlink(), "Unexpected symlink")
            z.write(p, name)
    with zipfile.ZipFile(ARCHIVE) as z:
        require(
            z.testzip() is None and all(z.read(n) == (ROOT / n).read_bytes() for n in FILES),
            "Dataset archive differs from source",
        )
    return hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()


def notebook(digest):
    cells = []

    def md(s):
        cells.append(dict(cell_type="markdown", metadata={}, source=s.strip().splitlines(True)))

    def code(s):
        compile(s, "colab", "exec")
        cells.append(
            dict(
                cell_type="code",
                metadata={},
                source=s.strip().splitlines(True),
                execution_count=None,
                outputs=[],
            )
        )

    md("""# DriveArm · SmolVLA fine-tuning
Use a fresh **free GPU** runtime. Stop if Google requests payment. Run cells in order.
Upload only DriveArm-Dataset.zip when prompted. No GitHub login, API key, Hub upload or tracking service.
The dataset stays in this runtime unless you separately save files. Keep the notebook and outputs private.
The 5,000-step run requires your confirmation after the smoke test. A free session may end before step 500.

## 1 · Check the accelerator before downloading anything""")
    code("""import os, sys, shutil, subprocess, hashlib, zipfile, json
from pathlib import Path
if not shutil.which("nvidia-smi") or subprocess.run(["nvidia-smi","-L"]).returncode:
    raise RuntimeError("No NVIDIA GPU. Select Runtime → Change runtime type → a free GPU, then reconnect.")
work=Path("/content/drivearm21")
work.mkdir(exist_ok=True)
os.chdir(work)
def command(*args):
    try:
        subprocess.run([str(x) for x in args],check=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError("Stopped. Read the preceding error. Check CUDA, network, disk or batch size before retrying.") from e
command("nvidia-smi","--query-gpu=name,memory.total,memory.free,driver_version","--format=csv")
if shutil.disk_usage(".").free < 22*2**30:
    raise RuntimeError("Use a fresh runtime with at least 22 GiB free disk.")""")
    md(
        """## 2 · Install isolated Python 3.11 and pinned libraries
The code below is embedded so the notebook needs no repository checkout. The virtual environment leaves the notebook kernel untouched."""
    )
    code(
        "#@title Write the embedded benchmark and LeRobot training helpers\nsources="
        + json.dumps({name: Path(name).read_text().splitlines(True) for name in SCRIPTS}, indent=1)
        + "\nfor name, text in sources.items():\n    Path(name).write_text(''.join(text))\n"
    )
    code(
        """command(sys.executable,"-m","pip","install","-q","uv==0.13.7")
uv=shutil.which("uv")
py=work/".venv/bin/python"
if not py.exists():
    command(uv,"venv","--python","3.11",".venv")
os.environ.update(UV_HTTP_TIMEOUT="900",UV_NO_CACHE="1",HF_HUB_DISABLE_TELEMETRY="1",
    WANDB_DISABLED="true",ACCELERATE_MIXED_PRECISION="no",OMP_NUM_THREADS="2")
def run(*args):
    command(py,"-u",*args)
command(uv,"pip","install","--python",py,"--torch-backend","cu126","-r","requirements-colab.txt",
        "torch==2.9.1+cu126","torchvision==0.24.1+cu126")
command(uv,"pip","check","--python",py)
run("-c","import torch, lerobot.scripts.lerobot_train; assert torch.cuda.is_available(), 'PyTorch cannot access CUDA'; print(torch.__version__,torch.cuda.get_device_name(),torch.cuda.mem_get_info()); print(torch.ones(1,device='cuda'))")"""
    )
    md(
        "## 3 · Upload the private dataset ZIP\nThe checksum binds this notebook to the validated 24 episodes. No evaluation data is used."
    )
    code("""from google.colab import files
import io
uploaded=files.upload()
if len(uploaded)!=1:
    raise ValueError("Upload only DriveArm-Dataset.zip")
payload=next(iter(uploaded.values()))
if hashlib.sha256(payload).hexdigest()!="DIGEST":
    raise ValueError("Wrong ZIP. Use the dataset paired with this notebook.")
with zipfile.ZipFile(io.BytesIO(payload)) as z:
    z.extractall("train")
del payload,uploaded
print("Training data verified")""".replace("DIGEST", digest))
    md(
        """## 4 · Strict checkpoint load and dataset checks
The full pinned SmolVLA base already contains the VLM. Load those weights once per process. Road RGB maps to camera1. Use six measured joints at time t and absolute calibrated targets starting at t. The latest 49 windows of an episode have padding. The trainer masks padded actions."""
    )
    code("""ready=False
run("fetch_smolvla.py")
run("train_colab.py","prepare")
ready=True""")
    md(
        """## 5 · Benchmark fresh GPU predictions
One cold call and ten fresh predictions include transfers, tokenization, normalization and synchronization. Compare p95 with 100 ms. Network delay is excluded. This measures speed only."""
    )
    code("""bench_ok=False
if not ready: raise RuntimeError("Complete preflight")
run("benchmark_smolvla.py","--device","cuda","--dataset","train","--threads","2")
timing=json.loads(Path("outputs/smolvla-2cuda.json").read_text())
print("GPU p95 ms",timing["p95_ms"],"peak allocated MiB",timing["gpu_peak_allocated_MiB"])
bench_ok=True""")
    md(
        """## 6 · One disposable training step
The official trainer runs forward, backward and optimizer update, then exits without saving. The full run reloads the base. Try batch 2 then 1 if GPU memory is insufficient. Keep the same batch when resuming. About 2.79 GiB for parameters, gradients and Adam moments before activations, CUDA and temporary buffers. Use the measured peak below to judge fit."""
    )
    code("""smoke_batch=None
BATCH=4
if not bench_ok: raise RuntimeError("Complete the benchmark")
run("train_colab.py","smoke","--batch",BATCH)
smoke_batch=BATCH""")
    md(
        """## 7 · Optional recovery storage
Default is local only. To authorize saving checkpoints to your own Google Drive, change USE_DRIVE to True and accept Google's prompt. Only checkpoints are copied. The free runtime filesystem is ephemeral. Two recent checkpoints are retained per invocation. After a disconnect, rerun sections 1–7 with the same settings and choose RESUME. Use a separate RUN_NAME and a fresh runtime for a new experiment. For a manually saved resume ZIP, upload it through the Files pane to /content and set MANUAL_ZIP to its absolute path."""
    )
    code(
        """USE_DRIVE=False
RUN_NAME="drivearm-21"
RESUME=False
MANUAL_ZIP=""
backup=None
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    if not RUN_NAME.replace("-","").replace("_","").isalnum():
        raise ValueError("Choose a simple run name")
    backup=Path("/content/drive/MyDrive")/RUN_NAME
    backup.mkdir(exist_ok=True)
local=Path("outputs/drivearm-run/checkpoints/last")
recovery=sorted(backup.glob("resume-*.zip")) if backup else []
if MANUAL_ZIP:
    if USE_DRIVE or not Path(MANUAL_ZIP).is_file():
        raise RuntimeError("For a manual restore disable Drive and supply your own resume ZIP")
    recovery=[Path(MANUAL_ZIP)]
print("Available recovery files",recovery,"Local checkpoint",local.resolve() if local.exists() else None)"""
    )
    md(
        """## 8 · Start or resume explicitly
5,000 steps, seed 21, log every 25, save every 500. FP32 preserves the benchmark precision. Frozen weights, one camera and no worker copies limit memory. The vision-language backbone is frozen. The action expert and projections have 99,880,992 trainable parameters. The policy predicts 50 actions (5 s) and deployment executes one (0.1 s) before looking again. Type TRAIN only after checking the preceding results. Interrupting loses work since the last completed checkpoint."""
    )
    code("""if smoke_batch!=BATCH: raise RuntimeError("Run smoke with this batch first")
args=["train_colab.py","train","--batch",BATCH]
if backup: args+=["--backup",backup]
if recovery and not RESUME:
    raise RuntimeError("A recovery checkpoint exists. Select RESUME or a new run name.")
if RESUME:
    source=recovery[-1] if recovery else local
    if not source.exists(): raise RuntimeError("Missing checkpoint. Refusing to restart.")
    args+=["--resume",source]
if input("Type TRAIN to start or resume on this free GPU: ").strip()!="TRAIN":
    raise RuntimeError("No training started")
run(*args)""")
    md(
        """## 9 · Inspect and download
These five observations are from training. Finite, denormalized outputs do not establish generalization or safe steering. This also works for the latest completed intermediate checkpoint. The policy ZIP includes the tokenizer, weights, config, motor contract and both processors. Keep the larger recovery checkpoint for resuming."""
    )
    code("""if not local.exists():
    if not recovery: raise RuntimeError("No completed checkpoint to export.")
    run("-c","from train_colab import *; check_final(restore(Path(sys.argv[1])))",recovery[-1])
else:
    run("train_colab.py","check")
files.download("DriveArm-policy.zip")""")
    md(
        "### Optional manual recovery download\nIf not using Drive, run this after an interruption while still connected. Save this ZIP for a future runtime."
    )
    code("""DOWNLOAD_RECOVERY=False
if DOWNLOAD_RECOVERY:
    if not local.exists(): raise RuntimeError("No complete local checkpoint yet")
    run("-c","from train_colab import *; snapshot((RUN/'checkpoints/last').resolve(),Path('manual'))")
    files.download(str(sorted(Path("manual").glob("resume-*.zip"))[-1]))""")
    NOTEBOOK.write_text(
        json.dumps(
            dict(
                nbformat=4,
                nbformat_minor=4,
                metadata=dict(kernelspec=dict(name="python3", display_name="Python 3")),
                cells=cells,
            ),
            indent=1,
        )
    )


if __name__ == "__main__":
    digest = archive()
    notebook(digest)
    print(ARCHIVE, ARCHIVE.stat().st_size, digest, NOTEBOOK)
