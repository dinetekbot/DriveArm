"""Add a standalone V2 route section to the local Kaggle notebook, reusing its input BIN."""
import json
from pathlib import Path
from package_circuits import digest, notebook

OUT = Path("outputs/kaggle")
LEVELS = {"easy":"Training S · 15 m, training layout V2-005",
          "normal":"Long Weave · 30 m, extended development route",
          "hard":"Orchard Square · 79.3 m, 2.40 m lane"}

def build():
    sha=digest(OUT/"DriveArm-inputs.bin")
    if sha not in (OUT/"DriveArm-Kaggle.ipynb").read_text():
        raise ValueError("Input and original notebook differ")
    book=notebook(sha,kaggle=True)
    cells=book["cells"]
    attempt=next("".join(c["source"]) for c in cells if "def attempt(" in "".join(c["source"]))
    setup=next(i for i,c in enumerate(cells) if "## 3 · Verify" in "".join(c["source"]))
    del cells[setup:]
    def append(kind,src):
        c=dict(cell_type=kind,metadata={},source=src.splitlines(True))
        if kind=="code":
            compile(src,"V2 cell","exec")
            c.update(execution_count=None,outputs=[])
        cells.append(c)
    append("markdown","## 3 · Load V2-7500 and check one prediction\nEasy uses a training road. Normal and Hard are new demonstration layouts with unverified performance.")
    append("code",'''run("sha256sum","-c","docs/tokenizer.sha256",cwd=root)
local("cw_recover.py","restore")
local("cw_recover.py","verify")
local("deployment.py","render")''')
    code='''# Run once after V2 setup in the existing Kaggle session.
import tempfile, json, zipfile
from pathlib import Path
from IPython.display import Video, display
v2policy = root/"outputs/cw-policy/backup/policy"
if not (v2policy/"model.safetensors").is_file():
    raise FileNotFoundError("Run the original V2 restore and verify cells first.")
v2dir = Path(tempfile.mkdtemp(prefix="v2-routes-",dir=root))
(v2dir/"circuits").mkdir()
for module in root.glob("*.py"):
    if module.name not in ("challenge.py","circuits.py"):
        (v2dir/module.name).symlink_to(module.resolve())
'''
    paths=[Path("challenge.py"),Path("circuits.py")]
    for level in LEVELS:
        p=Path(f"circuits/v2-{level}.json")
        if digest(p)!=p.with_suffix(".sha256").read_text().strip():
            raise ValueError(f"Changed config {p}")
        paths.extend([p,p.with_suffix(".sha256")])
    for p in paths:
        source = Path("src") / p if p.suffix == ".py" else p
        code+=f'(v2dir/{str(p)!r}).write_bytes({source.read_bytes()!r})\n'
    code+='''
def v2evaluate(level,*options):
    local(v2dir/"challenge.py",v2dir/"circuits"/(level+".json"),"--evaluate",v2policy,"--device","cuda",*options)
'''
    code+=attempt.replace('def attempt(level):','''def v2test(level):
    if level not in ("easy","normal","hard"):
        raise ValueError("Choose easy, normal or hard")
    level = "v2-"+level''').replace('    evaluate(level,','    v2evaluate(level,').replace('root/"circuits"','v2dir/"circuits"')
    code+='\n    return report\n\nv2evaluate("v2-easy","--smoke")\nprint("Ready. Run v2test(\'easy\')")\n'
    append('code',code)
    (OUT/'v2-routes-cell.py').write_text(code)
    for level,label in LEVELS.items():
        append('markdown',f'### {level.title()} · {label}\nDownload the result ZIP from the Output panel before disconnecting.')
        append('code',f'{level}_result = v2test("{level}")')
    (OUT/'DriveArm-V2-Routes.ipynb').write_text(json.dumps(book,indent=1))

if __name__=='__main__':
    build()
