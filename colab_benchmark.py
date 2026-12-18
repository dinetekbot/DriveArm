"""Generate a local, self-contained Colab notebook from ten PR 16 samples."""

import base64
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import human_dataset as hd


def samples():
    ds = hd.read(hd.ROOT)
    frames = np.linspace(0, len(ds) - 1, 10, dtype=int)
    rows = [ds[int(i)] for i in frames]
    stats = np.array(
        [ds.meta.stats[k][name] for k in (hd.STATE, hd.ACTION) for name in ("mean", "std")],
        dtype=np.float32,
    )
    result = BytesIO()
    np.savez_compressed(
        result,
        frames=frames,
        task=hd.TASK,
        stats=stats,
        rgb=np.stack([r[hd.IMAGE].numpy() for r in rows]),
        state=np.stack([r[hd.STATE].numpy() for r in rows]),
    )
    return result.getvalue()


def cell(code):
    return dict(
        cell_type="code",
        metadata={},
        source=code.splitlines(True),
        outputs=[],
        execution_count=None,
    )


def main():
    payload = BytesIO()
    with ZipFile(payload, "w", ZIP_DEFLATED) as z:
        for name in (
            "benchmark_smolvla",
            "policy_data",
            "fetch_smolvla",
            "human_dataset",
            "teaching",
            "vehicle",
            "bodywork",
            "steering",
        ):
            z.write(name + ".py")
        z.writestr("samples.npz", samples())
    blob = base64.b64encode(payload.getvalue()).decode()
    cells = [
        dict(
            cell_type="markdown",
            metadata={},
            source=[
                "# DriveArm • GPU inference only\n",
                "Use a free GPU runtime with no paid units. This notebook contains ten road observations and statistics. Keep private. No training or control.",
            ],
        ),
        cell("""import subprocess
subprocess.run(['nvidia-smi','-L'],check=True)"""),
        cell(
            """import subprocess,sys
subprocess.run([sys.executable,'-m','pip','install','-q','lerobot[smolvla]==0.4.4','transformers==4.57.6','mujoco==4.1.0'],check=True)"""
        ),
        cell(f"""import base64, io, zipfile
with zipfile.ZipFile(io.BytesIO(base64.b64decode('{blob}'))) as bundle:
    bundle.extractall('.')"""),
        cell("""import sys, subprocess
def run(*args):
    subprocess.run([sys.executable,*args],check=True)
run('-c','import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())')
run('fetch_smolvla.py')
run('benchmark_smolvla.py','--device','cuda','--samples','samples.npz')
from google.colab import files
files.download('outputs/smolvla-4cuda.json')"""),
    ]
    notebook = dict(
        nbformat=4,
        nbformat_minor=4,
        metadata=dict(kernelspec=dict(name="python3", display_name="Python 3")),
        cells=cells,
    )
    Path("outputs/DriveArm-GPU.ipynb").write_text(json.dumps(notebook))


if __name__ == "__main__":
    main()
