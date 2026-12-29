"""Build private Colab or Kaggle inputs locally. Never sends data."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED

from release_assets import POLICY, SCENE, ORIGINAL_SCENE

OUT = Path("outputs/colab")
ZIP = OUT / "DriveArm-inputs.zip"
NOTEBOOK = OUT / "DriveArm-Circuits.ipynb"
MODULES = """bodywork challenge circuits collect cw_archive cw_recover cw_release cw_source
deployment drive drivearm_policy finger human_dataset policy_data release_assets roads
steering stress stress_suite teaching vehicle""".split()


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def bundle():
    SCENE.verify(SCENE.path)
    POLICY.verify(POLICY.path)
    temp = ZIP.with_suffix(".partial")
    with ZipFile(temp, "w", compression=ZIP_DEFLATED) as z:
        for name in MODULES:
            z.write(Path("src") / (name + ".py"), name + ".py")
        z.write("requirements/requirements-colab.txt", "requirements-colab.txt")
        z.write("docs/v2-verified-007500.json", "outputs/v2-logs/v2-verified-007500.json")
        z.write("docs/v2-verified-007500.json")
        z.write("docs/tokenizer.sha256")
        for line in Path("docs/tokenizer.sha256").read_text().splitlines():
            sha, path = line.split()
            if digest(Path(path)) != sha:
                raise ValueError("Tokenizer checksum mismatch")
            z.write(path)
        for level in ("easy", "normal", "hard"):
            config = Path(f"circuits/{level}.json")
            pin = config.with_suffix(".sha256")
            if digest(config) != pin.read_text().strip():
                raise ValueError("Circuit checksum mismatch")
            z.write(config)
            z.write(pin)
        with ZipFile(SCENE.path) as scene:
            xml = scene.read("mujoco_scene.xml")
            xml, count = re.subn(rb'(<mujoco model=")env_[a-fA-F0-9-]+(")', rb'\g<1>DriveArm\2', xml)
            if count != int(SCENE == ORIGINAL_SCENE):
                raise ValueError("Check scene label before packing")
            z.writestr("outputs/cw7/mujoco_scene.xml", xml)
            for name in scene.namelist():
                if re.fullmatch(r"assets/[a-zA-Z0-9_.-]+\.stl", name):
                    z.writestr("outputs/cw7/" + name, scene.read(name))
        z.write(POLICY.path, compress_type=ZIP_STORED)
    temp.replace(ZIP)
    return digest(ZIP)


def demo_cell(*, standalone=True):
    lines = ["# Run after the original attempt() definition in the active Kaggle session.",
             "if 'attempt' not in globals() or not (root / 'challenge.py').is_file():",
             "    raise RuntimeError('Run the setup and attempt definition cells first.')"]
    if not standalone:
        lines = []
    for level in ("easy", "normal", "hard"):
        path = Path(f"circuits/demo-{level}.json")
        expected = path.with_suffix(".sha256").read_text().strip()
        if digest(path) != expected:
            raise ValueError(f"Changed demo layout: {path}")
        lines.extend([f"path = root / '{path}'", f"data = {path.read_bytes()!r}",
                      f"if hashlib.sha256(data).hexdigest() != '{expected}':",
                      "    raise ValueError('Demo configuration checksum mismatch')",
                      "path.write_bytes(data)",
                      f"path.with_suffix('.sha256').write_text('{expected}\\n')"])
    if standalone:
        lines.append('print("Ready. Start with attempt(\'demo-easy\').")')
    return "\n".join(lines) + "\n"


def notebook(sha, *, kaggle=False, demos=False):
    cells = []

    def add(kind, text):
        cell = dict(cell_type=kind, metadata={}, source=text.strip().splitlines(True))
        if kind == "code":
            compile(text, "Colab cell", "exec")
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    def code(text):
        add("code", text)

    def note(text):
        add("markdown", text)

    if kaggle:
        note("""# DriveArm · Kaggle GPU circuit runs
Keep this notebook and the input dataset private. Attach **DriveArm-inputs.bin** as a private dataset, enable Internet for packages and select an NVIDIA GPU accelerator. Run cells in order. This is inference only. Do not attach credentials or a Drive folder. Only result ZIPs are written to `/kaggle/working`. Download them before closing the session.""")
    else:
        note("""# DriveArm · Live circuit attempts
Frozen SmolVLA V2-7500 · CUDA · simulated SO-101

Choose **Runtime → Change runtime type → GPU** and run the first cell before uploading anything. Use a free GPU if available. Stop if prompted to pay. No Google Drive mount, Cyberwave login or training is needed. Run the cells in order. The VM is temporary. Download each result before disconnecting.""")
    code('''
from pathlib import Path
import hashlib, json, os, shutil, subprocess, sys, tempfile, zipfile
from IPython.display import Video, display

def run(*args, cwd=None):
    subprocess.run([str(a) for a in args], cwd=cwd, check=True)

if not shutil.which("nvidia-smi"):
    raise RuntimeError("No NVIDIA GPU. Select a GPU runtime and reconnect.")
run("nvidia-smi", "--query-gpu=name,driver_version,memory.free,memory.total", "--format=csv")
if not shutil.which("ffmpeg"):
    raise RuntimeError("FFmpeg is missing. Use a GPU image with FFmpeg installed.")
''')
    if kaggle:
        note("""## 1 · Verify the attached dataset
Attach the single .bin file without renaming it. It contains the same bytes as the Colab ZIP. The notebook checks the exact length and SHA-256 before extracting it into temporary storage.""")
        source = '''
work = Path("/kaggle/working")
scratch = Path("/tmp")
matches = list(Path("/kaggle/input").rglob("DriveArm-inputs.bin"))
if len(matches) != 1:
    raise RuntimeError(f"Expected one DriveArm-inputs.bin under /kaggle/input, found {len(matches)}. Check the private dataset.")
archive = matches[0]
'''
    else:
        note("""## 1 · Upload and check the inputs
In the left **Files** panel, upload **DriveArm-inputs.zip** to the runtime under `/content`. Wait until the upload finishes. Keep the ZIP private.""")
        source = '''
from google.colab import files
work = scratch = Path("/content")
archive = work / "DriveArm-inputs.zip"
if not archive.is_file():
    raise FileNotFoundError("Upload DriveArm-inputs.zip to /content and wait for completion.")
'''
    code(source + '''
print("Free disk (GiB)", round(shutil.disk_usage(scratch).free / 2**30, 1))
def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()
expected_size = BUNDLE_BYTES
size = archive.stat().st_size
print(f"Uploaded {size:,} of {expected_size:,} bytes ({size/expected_size:.1%})")
if size < expected_size:
    raise ValueError("Incomplete ZIP. Wait for the upload to finish, then rerun this cell. If the transfer stopped, retry the upload.")
if size > expected_size:
    raise ValueError("Larger than expected. Use the ZIP paired with this notebook.")
actual = checksum(archive)
if actual != "BUNDLE_SHA":
    print("Received SHA-256", actual)
    raise ValueError("Size matches, but contents differ. Re-upload the original ZIP paired with this notebook.")
root = Path(tempfile.mkdtemp(prefix="DriveArm-", dir=scratch))
with zipfile.ZipFile(archive) as z:
    z.extractall(root)
print("Private inputs verified", root)
'''.replace("BUNDLE_SHA", sha).replace("BUNDLE_BYTES", str(ZIP.stat().st_size)))
    note("""## 2 · Install a separate Python 3.11 environment
This uses the project's pinned CUDA wheels. A failed driver check stops the notebook. It never falls back to CPU.""")
    code('''
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  MUJOCO_GL="egl", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
tools = root / "tools"
run(sys.executable, "-m", "pip", "install", "-q", "--target", tools, "uv==0.13.7")
uv = tools / "bin/uv"
env = root / ".venv"
py = env / "bin/python"
if not py.exists():
    run(uv, "venv", "--python", "3.11", env)
backend = subprocess.check_output([py, "deployment.py", "cuda"], cwd=root, text=True).strip()
print("PyTorch backend", backend, flush=True)
run(uv, "pip", "install", "--python", py, "--torch-backend", backend,
    "-r", "requirements-colab.txt", "torch==2.9.1+"+backend, "torchvision==0.24.1+"+backend,
    "mujoco==4.1.0", cwd=root)
run(uv, "pip", "check", "--python", py)
def local(*args):
    run(py, "-u", *args, cwd=root)
local("-c", "import torch; from deployment import select_device; select_device(torch,'cuda'); print(torch.cuda.get_device_name(), torch.cuda.mem_get_info())")
''')
    if demos:
        note("""## Preview the three alternative circuits
These layouts were designed after the original attempts. Keep their results separate from independent evaluation. This cell renders all three maps without loading the policy. Run the next section when ready to drive.""")
        code(demo_cell(standalone=False) + """
from IPython.display import Image
for level in ("demo-easy", "demo-normal", "demo-hard"):
    preview = root / (level + ".jpg")
    local("challenge.py", f"circuits/{level}.json", "--preview", preview)
    display(Image(filename=str(preview)))
""")
    note("""## 3 · Verify the model and predict one real action
This stage checks the tensors, tests rendering, and applies one motor command on Easy. A pass only covers 0.1 simulated seconds.""")
    code('''
run("sha256sum", "-c", "docs/tokenizer.sha256", cwd=root)
local("cw_recover.py", "restore")
local("cw_recover.py", "verify")
local("deployment.py", "render")
policy = root / "outputs/cw-policy/backup/policy"
def evaluate(level, *options):
    local("challenge.py", f"circuits/{level}.json", "--evaluate", policy, "--device", "cuda", *options)
''' + ('evaluate("demo-easy", "--smoke")' if demos else 'evaluate("easy", "--smoke")'))
    note("""## 4 · Run full attempts
Run Easy first. Each attempt starts fresh with seed 21. Physics pauses for each prediction. The silent MP4 plays at simulation speed. A lane exit disqualifies a clean finish, even if the lap is completed. Keep failed attempts. Each cell creates its own ZIP with the video, report, predicted targets and circuit definition. Download each ZIP from the runtime output folder before leaving.""")
    code('''
def attempt(level):
    from uuid import uuid4
    name = "DriveArm-" + level + "-" + uuid4().hex[:8]
    out = root / "outputs" / name
    evaluate(level, "--out", out)
    report = json.loads((out / "result.json").read_text())
    print("Status", report["status"], "| Completed", report["completed"], "| Clean", report["clean"],
          "| Compliance", report["compliance"], "| First exit (s)", report["exit_s"])
    video = out / (level + ".mp4")
    if (out / "actions.jsonl").stat().st_size:
        run("ffmpeg", "-v", "error", "-xerror", "-i", out / "lap.mp4", "-an",
            "-c:v", "libx264", "-crf", "15", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", video)
    dest = work / (name + ".zip")
    with zipfile.ZipFile(dest, "x") as z:
        for p in [out/"result.json", out/"actions.jsonl", root/"circuits"/(level+".json"),
                  root/"circuits"/(level+".sha256"), video]:
            if p.exists():
                z.write(p, p.name)
    print("Save", dest, "before disconnecting.")
    DOWNLOAD_RESULT
    if video.exists():
        display(Video(str(video), embed=True, width=720))
'''.replace("DOWNLOAD_RESULT", 'print("Download from the Output panel:", dest.name)' if kaggle else "files.download(str(dest))"))
    for level, name in (("easy","Orchard Park"),("normal","River Esses"),("hard","Harbour Steps")):
        if demos:
            level, name = "demo-" + level, name + " Demo"
        note(f"### {level.title()} · {name}")
        code(f'attempt("{level}")')
    note("Keep the three downloaded ZIPs together. Return the reports and videos for review. Do not share the private input ZIP or credentials.")
    return dict(cells=cells, metadata=dict(accelerator="GPU", kernelspec=dict(
        display_name="Python 3", language="python", name="python3")), nbformat=4, nbformat_minor=0)


if __name__ == "__main__":
    os.umask(0o077)
    OUT.mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kaggle", action="store_true", help="Reuse the already verified Colab bundle")
    args = parser.parse_args()
    if args.kaggle:
        sha = digest(ZIP)
        if sha not in NOTEBOOK.read_text():
            raise SystemExit("Input ZIP does not match its Colab notebook. Check the original pair.")
        folder = Path("outputs/kaggle")
        folder.mkdir(parents=True, exist_ok=True)
        data = folder / "DriveArm-inputs.bin"
        # Use a hard link to avoid another gigabyte and automatic ZIP extraction.
        if not data.exists() or not data.samefile(ZIP):
            temp = folder / "DriveArm-inputs.bin.partial"
            os.link(ZIP, temp)
            temp.replace(data)
        destination = folder / "DriveArm-Kaggle.ipynb"
        (folder / "demo-cell.py").write_text(demo_cell())
        (folder / "DriveArm-Demos.ipynb").write_text(json.dumps(
            notebook(sha, kaggle=True, demos=True), indent=1, ensure_ascii=False))
    else:
        sha = bundle()
        destination, data = NOTEBOOK, ZIP
    destination.write_text(json.dumps(notebook(sha, kaggle=args.kaggle), indent=1, ensure_ascii=False))
    print(destination, data, data.stat().st_size, sha)
