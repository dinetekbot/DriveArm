"""Package the last verified FP32 policy and check standalone inference."""
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

import torch
import train_colab as tc

torch.manual_seed(21)
torch.set_float32_matmul_precision("highest")
torch.backends.cudnn.allow_tf32 = False
tc.VLM = Path("outputs/smolvlm-fp32")
last = tc.RUN / "checkpoints/005000"
assert (last.parent/"last").resolve() == last.resolve()
assert "FINISH " in Path("logs/training.log").read_text()
for step in range(500, 5001, 500):
    record = json.loads(Path(f"logs/verified-{step:06d}.json").read_text())
    assert record["step"] == step
    path = last.parent / f"{step:06d}"
    assert sum((path/name).stat().st_size for name in record["sha256"]) == record["size"]
for name, digest in record["sha256"].items():
    with (last/name).open("rb") as file:
        assert hashlib.file_digest(file,"sha256").hexdigest() == digest
assert int(subprocess.check_output(["du","-sB1","."]).split()[0]) < 36*2**30
archive = Path("DriveArm-policy.zip")
dest = Path("outputs/deployment-5000")
assert not archive.exists() and not dest.exists()
tc.portable(last/"pretrained_model",archive)
with zipfile.ZipFile(archive) as data:
    assert data.testzip() is None
    data.extractall(dest)
bundle = tc.load(dest/"DriveArm", "cuda")
assert all(p.dtype == torch.float32 for p in bundle[0].parameters())
ds = tc.dataset()
tc.check_processors(bundle[1],bundle[2],ds)
for i in [0,891,1782,2673,len(ds)-1]:
    sample=ds[i]
    action=tc.predict(bundle,sample[tc.IMAGE],sample[tc.STATE])
    assert action.shape==(50,6)
    print("Training frame",i,"first target",action[0])
with archive.open("rb") as f:
    print("EXPORT PASS",archive.stat().st_size,hashlib.file_digest(f,"sha256").hexdigest())
