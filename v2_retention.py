"""Run after the final test. Preserve two complete recovery points and ranked candidates."""
import json
from pathlib import Path
from v2_protocol import digest,read
from v2_score import results,summarize,rank

root=Path("outputs")
cp=root/"v2-run/checkpoints"
selected=read(root/"v2-selection.json")
assert __debug__ and (cp/"last").resolve()==(cp/"010000").resolve()
step=selected["step"]
final=summarize(results(root,f"final-{step}"))
assert final["sha256"]==selected["sha256"]
scores=selected["scores"]
assert step==max((s for s in scores.values() if not s["unsafe"]),key=rank)["step"]
full={step,10000}
policies={s["step"] for s in scores.values()}|full
retire=[]
for n in range(1250,10001,1250):
    folder=cp/f"{n:06d}"
    record=read(Path(f"logs/v2-verified-{n:06d}.json"))
    assert record["step"]==n
    for name,h in record["sha256"].items():
        p=folder/name
        assert p.resolve()==Path.cwd()/p and p.is_file()
        if n in full or (n in policies and name.startswith("pretrained_model/")):
            assert digest(p)==h
        elif name in ("pretrained_model/model.safetensors","training_state/optimizer_state.safetensors"):
            assert p.stat().st_nlink==1
            retire.append(p)
    if n==step:
        assert record["sha256"]["pretrained_model/model.safetensors"]==selected["sha256"]
assert len(retire)==10
with Path("logs/v2-retired.json").open("x") as f:
    json.dump({str(p):p.stat().st_size for p in retire},f,indent=2)
for p in retire:
    p.unlink()
print("Retained policies",sorted(policies),"full",sorted(full))
