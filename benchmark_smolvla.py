"""Offline CPU or CUDA timing of fresh predictions on DriveArm human observations. No commands."""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import resource
from time import perf_counter

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"


import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, SmolVLAConfig
from safetensors.torch import load_model

from human_dataset import ROOT, STATE, ACTION, IMAGE, read, require

from fetch_smolvla import BASE, VLM, HASH


def rss():
    fields = Path("/proc/self/status").read_text().splitlines()
    return int(next(line for line in fields if line.startswith("VmRSS:")).split()[1]) / 1024


def policy():
    weights = BASE / "model.safetensors"
    with weights.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == HASH, "Wrong checkpoint")
    config = PreTrainedConfig.from_pretrained(BASE)
    require(isinstance(config, SmolVLAConfig), "Wrong policy type")
    config.device = "cpu"
    config.vlm_model_name = str(VLM.resolve())
    # All backbone parameters are in the complete policy. Avoid loading two models.
    config.load_vlm_weights = False
    net = SmolVLAPolicy(config)
    load_model(net, str(weights), strict=True, device="cpu")
    return net.float().eval()


def benchmark(root, threads, count, device="cpu", samples=None):
    cuda = device == "cuda"
    if cuda:
        require(torch.cuda.is_available(), "CUDA unavailable. Stop here, no fallback.")
        torch.cuda.reset_peak_memory_stats()
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(17)
    if samples:
        with np.load(samples, allow_pickle=False) as data:
            frames = data["frames"]
            observations = [
                {
                    IMAGE: torch.from_numpy(rgb),
                    STATE: torch.from_numpy(state),
                    "task": str(data["task"]),
                }
                for rgb, state in zip(data["rgb"], data["state"], strict=True)
            ]
            center, scale, bias, spread = torch.from_numpy(data["stats"])
            require(len(frames) == len(observations) == count, "Check sample count")
    else:
        dataset = read(root)
        frames = np.linspace(0, len(dataset) - 1, count, dtype=int)
        # Only the permitted policy observations enter the timed path.
        observations = [
            {k: row[k] for k in (STATE, IMAGE, "task")} for row in (dataset[int(i)] for i in frames)
        ]

        def stats(k):
            return [
                torch.as_tensor(dataset.meta.stats[k][key], dtype=torch.float32)
                for key in ("mean", "std")
            ]

        center, scale = stats(STATE)
        bias, spread = stats(ACTION)
    before = rss()
    start = perf_counter()
    net = policy().to(device)
    if cuda:
        torch.cuda.synchronize()
    load_s = perf_counter() - start
    gc.collect()
    loaded = rss()
    tokenizer = net.model.vlm_with_expert.processor.tokenizer
    print(
        f"Loaded {sum(p.numel() for p in net.parameters())} parameters in {load_s:.2f} s",
        flush=True,
    )

    @torch.inference_mode()
    def predict(row):
        tokens = tokenizer(
            [row["task"] + "\n"],
            padding="max_length",
            max_length=net.config.tokenizer_max_length,
            truncation=True,
            return_tensors="pt",
        )
        batch = {
            "observation.images.camera1": row[IMAGE].unsqueeze(0),
            STATE: ((row[STATE] - center) / (scale + 1e-8)).unsqueeze(0),
            "observation.language.tokens": tokens.input_ids,
            "observation.language.attention_mask": tokens.attention_mask.bool(),
        }
        out = net.predict_action_chunk({k: v.to(device) for k, v in batch.items()}).cpu()
        return out * (spread + 1e-8) + bias

    times = []
    for i, row in enumerate([observations[0], *observations]):
        net.reset()
        start = perf_counter()
        result = predict(row)
        if cuda:
            torch.cuda.synchronize()
        ms = 1000 * (perf_counter() - start)
        require(
            tuple(result.shape) == (1, 50, 6) and torch.isfinite(result).all().item(), "Prediction"
        )
        if i == 0:
            cold = ms
        else:
            times.append(ms)
        print("Fresh chunk", i, round(ms, 1), "ms", flush=True)
    report = dict(
        torch=torch.__version__,
        device=device,
        gpu=torch.cuda.get_device_name() if cuda else None,
        cuda_version=torch.version.cuda if cuda else None,
        gpu_peak_allocated_MiB=torch.cuda.max_memory_allocated() / 2**20 if cuda else None,
        gpu_peak_reserved_MiB=torch.cuda.max_memory_reserved() / 2**20 if cuda else None,
        dtype="fp32",
        threads=threads,
        load_including_checksum_s=load_s,
        frame_indices=frames.tolist(),
        cold_ms=cold,
        fresh_ms=times,
        median_ms=float(np.median(times)),
        p95_ms=float(np.percentile(times, 95)),
        deadline_misses=sum(x > 100 for x in times),
        before_model_MiB=before,
        loaded_MiB=loaded,
        final_MiB=rss(),
        peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        output_shape=list(result.shape),
        steps=net.config.num_steps,
    )
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--samples", type=Path)
    args = parser.parse_args()
    require(1 <= args.threads <= 12 and 2 <= args.count <= 150, "Invalid sample or thread count")
    result = benchmark(args.dataset, args.threads, args.count, args.device, args.samples)
    Path(f"outputs/smolvla-{args.threads}{args.device}.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
