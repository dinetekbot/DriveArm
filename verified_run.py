"""Verify each LeRobot snapshot before publishing last. No checkpoint rotation."""
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time

import torch
from safetensors import safe_open
from lerobot.scripts import lerobot_train as official

def verify(path, step, *, steps=5000, prefix="verified"):
    model, state = path/"pretrained_model", path/"training_state"
    def read(p):
        return json.loads(p.read_text())
    assert read(state/"training_step.json")["step"] == step
    assert read(state/"scheduler_state.json")["last_epoch"] == step
    assert read(state/"optimizer_param_groups.json")
    cfg = read(model/"train_config.json")
    assert cfg["batch_size"] == 4 and cfg["seed"] == 21 and cfg["steps"] == steps
    policy = read(model/"config.json")
    assert policy["chunk_size"] == 50 and policy["n_action_steps"] == 1
    assert not policy["use_amp"]
    for name in ("preprocessor", "postprocessor"):
        assert read(model/f"policy_{name}.json")
        assert list(model.glob(f"policy_{name}*.safetensors"))
    assert (state/"rng_state.safetensors").is_file()
    assert (state/"optimizer_state.safetensors").stat().st_size > 790000000
    assert (model/"model.safetensors").stat().st_size > 1800000000
    manifest = {}
    for file in sorted(path.rglob("*")):
        if not file.is_file():
            continue
        if file.suffix == ".safetensors":
            with safe_open(file, framework="pt", device="cpu") as f:
                for k in f.keys():
                    v = f.get_tensor(k)
                    if v.is_floating_point():
                        assert v.dtype == torch.float32 and torch.isfinite(v).all(), k
        with file.open("rb") as stream:
            os.fsync(stream.fileno())
            manifest[str(file.relative_to(path))] = hashlib.file_digest(stream,"sha256").hexdigest()
    used = int(subprocess.check_output(["du","-sB1","."]).split()[0])
    result = dict(time=time.time(), step=step, storage=used,
                  size=sum((path/f).stat().st_size for f in manifest), sha256=manifest)
    with Path(f"logs/{prefix}-{step:06d}.json").open("x") as out:
        json.dump(result, out, indent=2)
        out.flush()
        os.fsync(out.fileno())
    print("VERIFIED",step,result["size"],used,time.time(),flush=True)

if __name__ == "__main__":
    assert __debug__ and sys.argv[1] in ("new","resume")
    print("START",time.time(),sys.argv[1],flush=True)
    save = official.save_checkpoint
    def checked_save(**kw):
        save(**kw)
        verify(kw["checkpoint_dir"],kw["step"])
    official.save_checkpoint = checked_save
    runpy.run_path("fp32_run.py",run_name="__main__")
    print("FINISH",time.time(),flush=True)
