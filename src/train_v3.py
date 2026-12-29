"""Experimental V3 fine-tuning on an isolated copy of V2 with mixed human data."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import shutil
import zipfile

import numpy as np
import torch
from policy_data import ACTION, IMAGE, STATE, TASK, require


def history(root):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset("drivearm/train", root=root, video_backend="pyav",
                        delta_timestamps={ACTION: [i/10 for i in range(50)]})
    require(len(ds)==16444 and ds.num_episodes==84 and ds.fps==10, "Expected combined-84")
    return ds


def historical_sample(ds, rng):
    ep = ds.meta.episodes[rng.randrange(ds.num_episodes)]
    row = ds[rng.randint(ep["dataset_from_index"], ep["dataset_to_index"]-50)]
    require(not row["action_is_pad"].any() and row["task"]==TASK, "Bad V2 sample")
    return {k: row[k] for k in (IMAGE, STATE, ACTION)}


def laps(root):
    episodes = []
    for path in sorted(root.glob("*.npz")):
        # Expand once on temporary storage. Map frames on demand to bound RAM.
        with zipfile.ZipFile(path) as z:
            folder = path.with_suffix("")
            for key in ("rgb", "state", "action"):
                file = folder / (key+".npy")
                if not file.exists():
                    z.extract(file.name, folder)
        rgb, state, action = [np.load(folder/(key+".npy"), mmap_mode="r")
                              for key in ("rgb", "state", "action")]
        n = len(rgb)
        require(n>=50 and rgb.shape==(n,200,320,3) and rgb.dtype==np.uint8
                and state.shape==action.shape==(n,6) and np.isfinite(state).all()
                and np.isfinite(action).all(), "Invalid lap")
        episodes.append((rgb,state,action))
    require(episodes, "No calibrated V3 laps")
    return episodes


def lap_sample(episodes, rng):
    rgb, state, action = rng.choice(episodes)
    i = rng.randrange(len(rgb)-49)
    return {IMAGE: torch.tensor(rgb[i]).permute(2,0,1).float()/255,
            STATE: torch.tensor(state[i]), ACTION: torch.tensor(action[i:i+50])}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--policy", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--steps", type=int, default=1)
    args = p.parse_args()
    if args.steps < 1 or (args.steps>1 and not args.output):
        p.error("Choose positive steps and a fresh --output for training.")
    from cw_source import SHA
    from drivearm_policy import load, CAM
    from deployment import select_device
    select_device(torch, "cuda")
    with (args.policy/"model.safetensors").open("rb") as f:
        require(hashlib.file_digest(f,"sha256").hexdigest()==SHA, "Expected V2-7500")
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
    rng = random.Random(21)
    torch.manual_seed(21)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    old = history(args.data/"train")
    new = laps(args.data/"laps")
    model, pre, _ = load(args.policy, "cuda")
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    cfg = model.config
    opt = torch.optim.AdamW(params, lr=1e-5, betas=tuple(cfg.optimizer_betas),
                            eps=cfg.optimizer_eps, weight_decay=cfg.optimizer_weight_decay)
    print("Trainable parameters", sum(p.numel() for p in params), "New laps", len(new))
    for step in range(1, args.steps+1):
        rows = [historical_sample(old,rng), lap_sample(new,rng)]
        batch = {k: torch.stack([row[k] for row in rows]) for k in (IMAGE, STATE, ACTION)}
        batch["task"] = [TASK]*2
        batch = pre(batch)
        require(batch[CAM].shape==(2,3,200,320) and batch[ACTION].shape==(2,50,6)
                and batch[STATE].shape==(2,6), "Invalid batch")
        opt.zero_grad(set_to_none=True)
        loss, _ = model(batch)
        require(torch.isfinite(loss).item(), "Nonfinite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, cfg.optimizer_grad_clip_norm, error_if_nonfinite=True)
        opt.step()
        if step==1 or step%10==0:
            print(step, "loss", loss.item(), "peak allocated GiB", torch.cuda.max_memory_allocated()/2**30)
        if args.output and (step%100==0 or step==args.steps):
            dest = args.output/f"v3-{step:05d}"
            shutil.copytree(args.policy, dest, ignore=shutil.ignore_patterns("model.safetensors"))
            from safetensors.torch import save_model
            save_model(model, str(dest/"model.safetensors"))
            with (dest/"model.safetensors").open("rb") as f:
                sha = hashlib.file_digest(f,"sha256").hexdigest()
            (dest/"v3.json").write_text(json.dumps(dict(parent=SHA,step=step,sha256=sha,lr=1e-5)))
            print("V3 candidate", dest, sha)


if __name__ == "__main__":
    main()
