"""Use a private float32 copy of the nested SmolVLM config before model construction."""
import json
from pathlib import Path
import sys

import torch
import fetch_smolvla as fetch

mode = sys.argv[1]
torch.set_float32_matmul_precision("highest")
torch.backends.cudnn.allow_tf32 = False
dst = Path("outputs/smolvlm-fp32")
dst.mkdir(exist_ok=True)
for src in fetch.VLM.iterdir():
    target = dst / src.name
    if src.name == "config.json":
        config = json.loads(src.read_text())
        config["text_config"]["torch_dtype"] = "float32"
        if not target.exists():
            target.write_text(json.dumps(config))
        assert json.loads(target.read_text()) == config
    elif src.is_file() and not target.exists():
        target.symlink_to(src.resolve())
fetch.VLM = dst

import train_colab as tc

tc.INIT = Path("outputs/init-fp32")


def curriculum_counts():
    manifest = json.loads(Path("curriculum-export.json").read_text())
    groups = list(manifest["groups"].values())
    if not (manifest["train_only"] and manifest["available"] == ["train"]
            and groups and all(g["split"] == "train" for g in groups)):
        raise ValueError("Expected a training-only collection export")
    episodes = sorted((e for g in groups for e in g["episodes"]), key=lambda e: e["episode"])
    if not episodes or not all(
        e["episode"] == i and e["accepted"] and e["split"] == "train" and e["frames"] >= 50
        for i, e in enumerate(episodes)
    ):
        raise ValueError("Check episode IDs, admission and chunk lengths")
    return dict(episodes=len(episodes), frames=sum(e["frames"] for e in episodes))


torch.manual_seed(tc.SEED)
original = tc.official.make_policy


def checked_policy(*args, **kwargs):
    policy = original(*args, **kwargs)
    assert all(p.dtype == torch.float32 for p in policy.parameters())
    print("Verified FP32 parameters", flush=True)
    return policy


tc.official.make_policy = checked_policy
if mode == "check":
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    cfg = tc.PreTrainedConfig.from_pretrained(fetch.BASE)
    cfg.load_vlm_weights = False
    cfg.vlm_model_name = str(dst.resolve())
    cfg.device = "cpu"
    model = SmolVLAPolicy(cfg)
    assert all(p.dtype == torch.float32 for p in model.parameters())
    print("Verified FP32 initialization")
elif mode == "smoke":
    counts = curriculum_counts() if Path("curriculum-export.json").exists() else {}
    tc.preflight("cuda", **counts)
    tc.train(4, True)
elif mode in ("measure", "recover"):
    import a6000_checked
    a6000_checked.main(mode)
elif mode in ("new", "resume"):
    if Path("curriculum-export.json").exists():
        tc.verify(tc.dataset(), **curriculum_counts())
    import gpu_train
    gpu_train.main()
else:
    raise ValueError(mode)
