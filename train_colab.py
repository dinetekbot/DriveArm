"""Local data checks and thin instrumentation for the official LeRobot 0.4.4 trainer."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time
import zipfile
import tempfile

from drivearm_policy import CAM, MAP, CONTRACT, load, predict, validate_config
import numpy as np
import torch
from lerobot.configs.default import DatasetConfig
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.scripts import lerobot_train as official
from fetch_smolvla import BASE, VLM, HASH
import policy_data as hd
from policy_data import require, STATE, IMAGE, ACTION

DATA = Path("train")
INIT = Path("outputs/drivearm-init")
RUN = Path("outputs/drivearm-run")
SEED = 21
STEPS = 5000


def dataset():
    return LeRobotDataset(
        "drivearm/train",
        root=DATA,
        video_backend="pyav",
        delta_timestamps={ACTION: [i / 10 for i in range(50)]},
    )


def verify(ds):
    require(
        len(ds) == 3565
        and ds.fps == 10
        and ds.num_episodes == 24
        and ds.meta.info["splits"] == {"train": "0:24"}
        and ds.meta.info["codebase_version"] == "v3.0",
        "Wrong dataset",
    )
    require(
        set(ds.features)
        == set(hd.FEATURES) | {"index", "frame_index", "timestamp", "episode_index", "task_index"},
        "Unexpected features",
    )
    for key in (STATE, ACTION):
        require(ds.features[key]["names"] == hd.JOINTS, "Wrong motor order")
        values = np.asarray(ds.hf_dataset.select_columns(key).with_format("numpy")[key])
        require(values.shape == (3565, 6) and np.isfinite(values).all(), "Invalid joint array")
        hd.check_stats(ds, key, values)
    for i in range(24):
        ep = ds.meta.episodes[i]
        for idx, n in [(ep["dataset_from_index"], 50), (ep["dataset_to_index"] - 1, 1)]:
            row = ds[int(idx)]
            require(
                row["task"] == hd.TASK
                and row[IMAGE].shape == (3, 200, 320)
                and int(row["episode_index"]) == i
                and row[ACTION].shape == (50, 6),
                "Bad frame",
            )
            np.testing.assert_array_equal(row["action_is_pad"].numpy(), np.arange(50) >= n)
    print("Verified 24 training episodes, 3565 frames, 10 Hz, RGB and six absolute targets.")


def prepare(ds, device):
    # Keep the Hub files intact. Build a local view with only one camera and fresh statistics.
    weights = BASE / "model.safetensors"
    with weights.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == HASH, "Checkpoint checksum failed")
    cfg = PreTrainedConfig.from_pretrained(BASE)
    cfg.device = device
    cfg.push_to_hub = False
    cfg.load_vlm_weights = False
    cfg.vlm_model_name = str(VLM.resolve())
    cfg.input_features = {key: cfg.input_features[key] for key in (STATE, CAM)}
    cfg.input_features[CAM].shape = (3, 200, 320)
    cfg.n_action_steps = 1
    cfg.scheduler_warmup_steps = 250
    cfg.scheduler_decay_steps = STEPS
    validate_config(cfg)
    INIT.mkdir(parents=True, exist_ok=True)
    target = INIT / weights.name
    if not target.exists():
        target.symlink_to(weights.resolve())
    require(target.samefile(weights), "Unexpected initialization weights")
    cfg.save_pretrained(INIT)
    pre, post = make_pre_post_processors(cfg, dataset_stats=ds.meta.stats)
    pre.steps[0].rename_map = MAP
    pre.save_pretrained(INIT)
    post.save_pretrained(INIT)
    return cfg


def check_processors(pre, post, ds):
    row = ds[0]
    batch = pre(torch.utils.data.default_collate([row]))
    torch.testing.assert_close(batch[CAM][0].cpu(), row[IMAGE])
    for key in (STATE, ACTION):
        stats = ds.meta.stats[key]
        mean, std = (torch.tensor(stats[k], dtype=torch.float32) for k in ("mean", "std"))
        torch.testing.assert_close(
            batch[key][0].cpu(), (row[key] - mean) / (std + 1e-8), atol=1e-4, rtol=1e-4
        )
    torch.testing.assert_close(post(batch[ACTION])[0].cpu(), row[ACTION])
    print("Camera, joint normalization and inverse action transform passed.")


def mask(batch):
    # 0.4.4 emits action_is_pad but SmolVLA.forward reads actions_id_pad.
    padding = batch["action_is_pad"]
    require(padding.shape == batch[ACTION].shape[:2], "Action padding mismatch")
    batch["actions_id_pad"] = padding.to(batch[ACTION].device)


def config(batch, smoke=False):
    policy = PreTrainedConfig.from_pretrained(INIT)
    policy.pretrained_path = INIT
    return TrainPipelineConfig(
        dataset=DatasetConfig(
            repo_id="drivearm/train", root=str(DATA), video_backend="pyav", use_imagenet_stats=False
        ),
        policy=policy,
        rename_map=MAP,
        output_dir=Path("outputs/smoke") if smoke else RUN,
        steps=1 if smoke else STEPS,
        seed=SEED,
        num_workers=0,
        batch_size=batch,
        save_checkpoint=not smoke,
        save_freq=500,
        log_freq=1 if smoke else 25,
        eval_freq=0,
    )


def describe(net):
    count = sum(p.numel() for p in net.parameters() if p.requires_grad)
    total = sum(p.numel() for p in net.parameters())
    require(
        0 < count < total
        and not any(p.requires_grad for p in net.model.vlm_with_expert.vlm.parameters()),
        "Check frozen components",
    )
    print(
        f"{count:,} trainable / {total:,} total parameters. FP32 weights + gradients + Adam moments estimate {(total+3*count)*4/2**30:.2f} GiB before activations."
    )


def preflight(device):
    ds = dataset()
    verify(ds)
    prepare(ds, device)
    model, pre, post = load(INIT, device, VLM)
    describe(model)
    check_processors(pre, post, ds)


def snapshot(folder, destination):
    """Publish a completed checkpoint only after all its files have copied."""
    destination.mkdir(parents=True, exist_ok=True)
    final = destination / f"resume-{folder.name}.zip"
    require(not final.exists(), f"Existing recovery file {final}. Resume or choose another run.")
    temp = final.with_suffix(".partial")
    with zipfile.ZipFile(temp, "w", allowZip64=True) as z:
        for p in folder.rglob("*"):
            if p.is_file():
                z.write(p, p.relative_to(folder))
    temp.replace(final)
    return final


def restore(archive):
    folder = Path("outputs/restored")
    # Only restore a ZIP produced by this run. Never follow paths from the trained config.
    with zipfile.ZipFile(archive) as z:
        for item in z.namelist():
            path = Path(item)
            require(
                path.parts[0] in ("training_state", "pretrained_model") and ".." not in path.parts,
                "Invalid recovery archive",
            )
        step = json.loads(z.read("training_state/training_step.json"))["step"]
        folder = folder / str(step)
        require(isinstance(step, int) and 0 < step <= STEPS and step % 500 == 0, "Unexpected step")
        folder.mkdir(parents=True, exist_ok=True)
        z.extractall(folder)
    return folder


def train(batch, smoke, backup=None, resume=None):
    cfg = config(batch, smoke)
    start = 0
    if resume:
        path = resume / "pretrained_model/train_config.json"
        cfg = TrainPipelineConfig.from_pretrained(path)
        require(
            cfg.policy.device == "cuda" or not torch.cuda.is_available(),
            "Expected CUDA configuration",
        )
        require(
            cfg.batch_size == batch
            and cfg.steps == STEPS
            and cfg.seed == SEED
            and cfg.rename_map == MAP
            and cfg.dataset.root == str(DATA)
            and cfg.output_dir == RUN
            and not cfg.policy.push_to_hub
            and not cfg.wandb.enable,
            "Resume the same DriveArm run, batch size and dataset",
        )
        validate_config(cfg.policy)
        cfg.resume = True
        # 0.4.4 validate() locates the optimizer state via this CLI field.
        sys.argv = [sys.argv[0], f"--config_path={path}"]
        start = json.loads((resume / "training_state/training_step.json").read_text())["step"]
        require(start < STEPS, "Already complete. Run the checkpoint check and download.")
    elif not smoke:
        require(not RUN.exists(), "Run already exists. Resume a completed checkpoint.")
        if backup:
            require(not list(backup.glob("resume-*.zip")), "Drive contains a run. Choose resume.")
    else:
        cfg.output_dir = Path(tempfile.mkdtemp()) / "smoke"

    original = official.update_policy
    saved = official.update_last_checkpoint
    began = None
    recent = []
    archives = []

    def instrument(metrics, policy, batch, *args, **kwargs):
        nonlocal began
        if began is None:
            began = time.perf_counter()
        mask(batch)
        require(
            batch[CAM].device.type == cfg.policy.device
            and batch[STATE].shape[-1] == 6
            and batch[ACTION].shape[1:] == (50, 6),
            "Expected CUDA images and 50 x 6 labels",
        )
        result = original(metrics, policy, batch, *args, **kwargs)
        values = metrics.to_dict(use_avg=False)
        step = metrics.steps + 1
        require(
            all(math.isfinite(float(values[k])) for k in ("loss", "lr", "grad_norm")),
            "Nonfinite update. Stop and inspect precision.",
        )
        if step == start + 1:
            require("losses_after_in_ep_bound" in result[1], "SmolVLA ignored action mask")
        if step == start + 1 or step % cfg.log_freq == 0:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            speed = (step - start) / (time.perf_counter() - began)
            print(
                f"step {step}/{cfg.steps} loss {values['loss']:.6f} lr {values['lr']:.3g} grad {values['grad_norm']:.3g} "
                f"{speed:.2f} steps/s ETA {(cfg.steps-step)/speed/60:.1f} min "
                f"CUDA allocated/peak/reserved {torch.cuda.memory_allocated()/2**30:.2f}/{torch.cuda.max_memory_allocated()/2**30:.2f}/{torch.cuda.max_memory_reserved()/2**30:.2f} GiB",
                flush=True,
            )
        return result

    def complete(folder):
        saved(folder)
        recent.append(folder)
        if backup:
            archives.append(snapshot(folder, backup))
            print("Drive recovery ready", archives[-1], flush=True)
            if len(archives) > 2:
                archives.pop(0).unlink()
        # Only rotate directories created by this invocation.
        if len(recent) > 2:
            shutil.rmtree(recent.pop(0))

    official.update_policy = instrument
    official.update_last_checkpoint = complete
    try:
        official.train(cfg)
    finally:
        official.update_policy = original
        official.update_last_checkpoint = saved


def portable(source, output):
    with zipfile.ZipFile(output, "w", allowZip64=True) as z:
        for p in source.iterdir():
            if p.suffix in (".safetensors", ".json"):
                z.write(p, "DriveArm/" + p.name)
        for p in VLM.iterdir():
            if p.suffix in (".json", ".txt"):
                z.write(p, "DriveArm/tokenizer/" + p.name)
        z.writestr("DriveArm/drivearm.json", json.dumps(CONTRACT))


def check_final(checkpoint):
    folder = checkpoint / "pretrained_model"
    bundle = load(folder, "cuda", VLM)
    ds = dataset()
    check_processors(*bundle[1:], ds)
    for i in np.linspace(0, len(ds) - 1, 5, dtype=int):
        row = ds[int(i)]
        targets = predict(bundle, row[IMAGE], row[STATE])
        print("Training observation", i, targets.shape, "first absolute targets [rad]", targets[0])
    output = Path("DriveArm-policy.zip")
    portable(folder, output)
    print("Deployment archive", output, output.stat().st_size, "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["prepare", "smoke", "train", "check"])
    parser.add_argument("--batch", type=int, choices=[1, 2, 4], default=4)
    parser.add_argument("--backup", type=Path)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    require(torch.cuda.is_available(), "No CUDA GPU. Stop and select a free GPU runtime.")
    torch.manual_seed(SEED)
    print(
        torch.cuda.get_device_name(),
        torch.cuda.get_device_properties(0).total_memory / 2**30,
        "GiB",
        torch.__version__,
    )
    try:
        if args.phase == "prepare":
            preflight("cuda")
        elif args.phase == "check":
            check_final(args.resume or RUN / "checkpoints/last")
        else:
            resume = restore(args.resume) if args.resume and args.resume.is_file() else args.resume
            train(args.batch, args.phase == "smoke", args.backup, resume)
    except torch.cuda.OutOfMemoryError as exc:
        raise SystemExit(
            "Out of GPU memory. Stop. Retry the smoke test with batch 2 or 1 before a fresh run. Preserve batch size for resume."
        ) from exc
