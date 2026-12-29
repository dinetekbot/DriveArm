"""Rebuild private Colab and Kaggle files from a verified DriveArm training root."""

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
    "recovery.py",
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


def notebook(digest, kaggle=False):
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

    platform = "Kaggle" if kaggle else "Colab"
    instructions = (
        "Keep the notebook and every input private. Enable Internet and Files only persistence before starting. Attach the dataset as a private input. Use an interactive session. Only the first GPU is used."
        if kaggle
        else "Upload the private ZIP only when prompted. Drive access requires explicit authorization in section 7."
    )
    md(f"""# DriveArm · {platform} resilient SmolVLA training
{instructions}
Use a free GPU only. Stop if asked to pay. Every segment requires confirmation.
The full schedule stays at 5,000 steps. Default pause after one verified checkpoint.
For export alone, run sections 1–4, 7 and 9. For CPU-only export see docs/guides/TRAINING.md.
## 1 · Check the accelerator""")
    code(f"""import os, sys, shutil, subprocess, hashlib, zipfile, json
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"]="0"
if not shutil.which("nvidia-smi") or subprocess.run(["nvidia-smi","-L"]).returncode:
    raise RuntimeError("No NVIDIA GPU visible. Check accelerator, quota and runtime connection.")
work=Path("{'/tmp/drivearm21' if kaggle else '/content/drivearm21'}")
work.mkdir(exist_ok=True)
os.chdir(work)
sys.path.insert(0,str(work))
def command(*args):
    try:
        subprocess.run([str(x) for x in args],check=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError("Stopped. Read the preceding error. Check CUDA, network, disk or batch size before retrying.") from e
command("nvidia-smi","--query-gpu=name,memory.total,memory.free,driver_version","--format=csv")
if shutil.disk_usage(".").free < 22*2**30:
    print("Low scratch space. Prefer at least 22 GiB free for installation and checkpoints.")""")
    md(
        """## 2 · Install isolated Python 3.11 and pinned libraries
The code below is embedded so the notebook needs no repository checkout. The virtual environment leaves the notebook kernel untouched."""
    )
    code(
        "#@title Write the embedded benchmark and LeRobot training helpers\nsources="
        + json.dumps({name: (Path("src" if name.endswith(".py") else "requirements") / name).read_text().splitlines(True) for name in SCRIPTS}, indent=1)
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
    if kaggle:
        hashes = {n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest() for n in FILES}
        code(
            """from recovery import extract_dataset
DATASET=""  # Optional exact path to ZIP or extracted train root under /kaggle/input
inputs=Path("/kaggle/input")
if not DATASET:
    options=list(inputs.rglob("DriveArm-Dataset.zip"))+[p.parent.parent for p in inputs.rglob("meta/info.json")]
    if len(options)!=1: raise ValueError("Set DATASET to the private ZIP or extracted training root")
    DATASET=options[0]
path=Path(DATASET)
extract_dataset(path,Path("train"),ZIPHASH if path.is_file() else FILEHASHES)
print("Training data verified")""".replace("ZIPHASH", repr(digest)).replace(
                "FILEHASHES", repr(hashes)
            )
        )
    else:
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
        """## 7 · Authorize recovery before training
Choose a private run folder. Storage holds the live log and full recovery ZIPs, including optimizer state.
Set RESUME_FROM only to import a trusted ZIP or a directory containing pretrained_model and training_state.
Otherwise continue the highest saved step in this folder. Leave the path empty after import.
This notebook rotates its own archives to retain the latest two after verification. Legacy ZIPs are preserved.
"""
        + (
            "Enable Files only persistence in notebook settings first. Confirm explicitly below. Download backups too. A VM failure can lose unsynced files."
            if kaggle
            else "Authorize Drive mounting only if you agree. Use the run name from your previous notebook to look for an old archive."
        )
    )
    storage = (
        """FILES_PERSISTENCE_CONFIRMED=False
if not FILES_PERSISTENCE_CONFIRMED:
    raise RuntimeError("Enable Files only persistence, keep outputs private, then set FILES_PERSISTENCE_CONFIRMED=True")
destination=Path("/kaggle/working")"""
        if kaggle
        else """USE_DRIVE=False
if not USE_DRIVE: raise RuntimeError("Set USE_DRIVE=True to authorize persistent logs and recovery in Google Drive.")
from google.colab import drive
drive.mount("/content/drive")
destination=Path("/content/drive/MyDrive")"""
    )
    code(
        """from recovery import latest, stream, verify_storage
backup=None
RUN_NAME="drivearm-21"
RESUME_FROM=""
if not RUN_NAME.replace("-","").replace("_","").isalnum(): raise ValueError("Invalid run name")
"""
        + storage
        + """
folder=destination/RUN_NAME
verify_storage(folder)
backup=folder
print("Storage verified",backup)
print("Recovery files",sorted(backup.glob("resume-*.zip")))"""
    )
    md(
        """## 8 · Train one segment
Select **resume** or deliberately choose **new**. Set SAVE_EVERY to a positive interval and SAVES to the number of checkpoints before pausing (0 continues to 5,000). Keep the original batch on resume. Run this cell again in resume mode to continue.
FP32, seed 21, log every 25 steps. The vision-language backbone stays frozen. 99,880,992 trainable parameters.
Each prediction covers 50 actions. Deployment executes one per observation. A crash can lose every update after the last completed archive."""
    )
    confirm = (
        'CONFIRM=""  # Set to TRAIN for this interactive run\nif CONFIRM!="TRAIN": raise RuntimeError("Training not authorized")'
        if kaggle
        else 'if input("Type TRAIN to start this segment: ").strip()!="TRAIN": raise RuntimeError("Training not authorized")'
    )
    code(
        """MODE="resume"
SAVE_EVERY=250
SAVES=1
if backup is None or smoke_batch!=BATCH: raise RuntimeError("Complete smoke and authorize storage first")
verify_storage(backup)
args=[py,"-u","train_colab.py","train","--batch",BATCH,"--backup",backup,"--save-every",SAVE_EVERY,"--saves",SAVES]
if MODE=="resume":
    source=latest(backup,RESUME_FROM)
    print("Resume",source)
    args+=["--resume",source]
elif MODE!="new" or RESUME_FROM or list(backup.glob("resume-*.zip")):
    raise RuntimeError("Choose resume or explicitly start new in an empty run folder.")
"""
        + confirm
        + """
stream([str(x) for x in args],backup/"training.log")
RESUME_FROM=""
"""
    )
    md(
        """## 9 · Export any completed checkpoint
Choose a trusted checkpoint path or leave empty for the latest saved step in this run.
This checks five training frames only. It cannot establish generalization. Keep the full recovery ZIP.
"""
        + (
            "Download DriveArm-policy.zip from the private output folder."
            if kaggle
            else "The portable policy will download to your browser."
        )
    )
    code(
        """EXPORT_FROM=""
source=latest(backup,EXPORT_FROM or (RESUME_FROM if not list(backup.glob("resume-*.zip")) else ""))
print("Exporting",source)
run("train_colab.py","check","--resume",source)
"""
        + (
            'shutil.copyfile("DriveArm-policy.zip",backup/"DriveArm-policy.zip")'
            if kaggle
            else 'files.download("DriveArm-policy.zip")'
        )
    )
    output = OUT / "DriveArm-Kaggle.ipynb" if kaggle else NOTEBOOK
    output.write_text(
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
    notebook(digest, kaggle=True)
    print(ARCHIVE, ARCHIVE.stat().st_size, digest, NOTEBOOK)
