"""Run the existing DriveArm stress evaluator with immutable V2 inputs."""
from pathlib import Path
import os
import sys

import torch
import stress_run as run
from stress_suite import Case
from v2_protocol import DATA, DEV, FINAL, digest, freeze, read


PROBES = {"control", "offset-minus10", "warm", "slalom", "combined"}


def main(tag):
    split, number = tag.split("-")
    step = int(number)
    assert __debug__ and split in ("dev","final") and str(step)==number
    assert os.environ["DRIVEARM_METRICS_ONLY"] == "1"
    assert digest(FINAL)=="adb6da24cfaf194f4a7636d60f10248308b4bca4b349b3f9633bf9950aa80fe5"
    assert freeze(DATA,DEV)==read(FINAL)
    if split=="final":
        assert read(Path("outputs/v2-selection.json"))["step"]==step
    plan = read(DEV)["plan"]["scenarios"] if split=="dev" else read(FINAL)["test"]
    if os.getenv("DRIVEARM_DEV_PROBE"):
        assert split=="dev"
        plan = [entry for entry in plan if entry["config"]["name"] in PROBES]
        assert len(plan)==len(PROBES)
    model = Path(f"outputs/v2-run/checkpoints/{step:06d}/pretrained_model")
    hashes = read(Path(f"logs/v2-verified-{step:06d}.json"))["sha256"]
    for path, expected in hashes.items():
        if path.startswith("pretrained_model/"):
            assert digest(model.parent/path)==expected
    sha = hashes["pretrained_model/model.safetensors"]
    if split=="final":
        assert read(Path("outputs/v2-selection.json"))["sha256"]==sha
    run.OUT = Path("outputs/v2-results")/tag
    run.OUT.mkdir(parents=True,exist_ok=True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32=False
    policy=run.load(model,"cuda",Path("outputs/smolvlm-fp32"))
    assert all(p.dtype==torch.float32 for p in policy[0].parameters())
    for entry in plan:
        c=Case(**entry["config"])
        path=run.OUT/(c.name+".json")
        if not path.exists():
            run.evaluate(c,policy,checkpoint=step,v2_sha256=sha)
        row=read(path)
        assert row["config"]==entry["config"] and row["layout"]==entry["layout"]
        assert row["v2_sha256"]==sha and row["checkpoint"]==step
        assert row["warnings"]==0 and row["teacher_Nm"]==0


if __name__=="__main__":
    main(sys.argv[1])
