"""Build a private training supplement for the existing Kaggle inference inputs."""
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from package_circuits import ZIP, NOTEBOOK, digest, notebook

OLD = Path("outputs/lerobot/combined-84")
OUT = Path("outputs/kaggle")


def training_notebook(base_sha, supplement_sha):
    nb = notebook(base_sha, kaggle=True)
    cells = nb["cells"]
    del cells[next(i for i,c in enumerate(cells) if "## 4 · Run full attempts" in "".join(c["source"])):]
    cells[0]["source"] = ["# DriveArm V3 · private pilot\nAttach the existing DriveArm-inputs.bin and the matching DriveArm-v3.bin privately. Enable Internet and a CUDA GPU. Run through the one-step memory test before choosing to train. Keep outputs private."]
    def add(kind, text):
        c = dict(cell_type=kind, metadata={}, source=text.splitlines(True))
        if kind=="code":
            compile(text,"V3 cell","exec")
            c.update(execution_count=None,outputs=[])
        cells.append(c)
    add("markdown","## 4 · Verify the training supplement and test one disposable update")
    add("code",f'''packs = list(Path("/kaggle/input").rglob("DriveArm-v3.bin"))
if len(packs)!=1 or checksum(packs[0])!="{supplement_sha}":
    raise ValueError("Attach the matching private DriveArm-v3.bin")
data = root / "v3"
with zipfile.ZipFile(packs[0]) as z:
    z.extractall(data)
summary = json.loads((data/"collection.json").read_text())
print("Original episodes", 84, "| New laps", len(summary), "| New frames", sum(row["frames"] for row in summary))
for level in sorted(set(row["level"] for row in summary)):
    print(level, sum(row["level"]==level for row in summary), "laps")
os.environ["HF_HOME"] = str(root/"hf-cache")
def train_v3(*args):
    local("train_v3.py", "--data", data, "--policy", policy, *args)
shutil.copyfile(data/"train_v3.py", root/"train_v3.py")
train_v3()''')
    add("markdown","## 5 · Optional pilot\nSet START to True only after checking peak memory. This starts again from V2, saves every 100 steps and leaves V2 untouched. Download the candidate directories before disconnecting. Training loss does not establish driving performance.")
    add("code",'''START = False
if START:
    from uuid import uuid4
    destination = work / ("DriveArm-V3-" + uuid4().hex[:8])
    train_v3("--steps", 300, "--output", destination)
    print(destination)''')
    return nb


def old_files():
    pins = json.loads((OLD/"checksums.json").read_text())
    for name, sha in pins.items():
        if name.startswith("train/"):
            path = OLD/name
            if digest(path)!=sha:
                raise ValueError(f"Changed V2 file {name}")
            yield path, name


def main():
    os.umask(0o077)
    paths = sorted(Path("outputs/v3").glob("*/drive-*.accepted.npz"))
    if not paths:
        raise SystemExit("No accepted V3 laps. Record a clean lap, then run ./scripts/record_v3.sh --prepare.")
    base = digest(ZIP)
    if base not in NOTEBOOK.read_text():
        raise ValueError("Local Colab input pair differs")
    OUT.mkdir(parents=True,exist_ok=True)
    dest = OUT/"DriveArm-v3.bin"
    temp = dest.with_suffix(".partial")
    summary = []
    with ZipFile(temp, "w") as z:
        z.write("src/train_v3.py", "train_v3.py")
        for path, name in old_files():
            z.write(path, name)
        for path in paths:
            level = path.parent.name
            with np.load(path) as d:
                if set(d.files)!={"rgb","state","action","circuit_sha256"} or str(d["circuit_sha256"])!=digest(Path("circuits")/(level+".json")):
                    raise ValueError(f"Unexpected lap {path}")
                frames = len(d["action"])
            name = f"laps/{level}-{path.name}"
            summary.append(dict(level=level, file=name, frames=frames, sha256=digest(path)))
            z.write(path, name)
        z.writestr("collection.json", json.dumps(summary, indent=2))
    temp.replace(dest)
    book = OUT/"DriveArm-V3.ipynb"
    book.write_text(json.dumps(training_notebook(base,digest(dest)), indent=1))
    print(len(paths), "laps plus combined-84. Keep private.", dest, book)


if __name__=="__main__":
    main()
