"""Offline private release preparation. No Hub login, upload or model execution."""

import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np

from policy_data import ACTION, FPS, IMAGE, JOINTS, STATE, TASK

ROOT = Path("outputs/cw-policy")
META = Path("outputs/lerobot/combined-84/train/meta")
if not META.exists():
    META = Path("combined84") / META
MANIFEST = Path("outputs/v2-logs/v2-verified-007500.json")
if not MANIFEST.exists():
    MANIFEST = Path("logs") / MANIFEST.name
SHA = "213b4c4475310c2bb908a514539834ca138c5e7faafdf0e5c3a80a3c36235e7e"
VLM = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
CAM = "observation.images.camera1"
NORM = {"VISUAL": "IDENTITY", "STATE": "MEAN_STD", "ACTION": "MEAN_STD"}
FILES = (
    "config.json",
    "policy_preprocessor.json",
    "policy_postprocessor.json",
    "policy_preprocessor_step_5_normalizer_processor.safetensors",
    "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
    "model.safetensors",
)
CONTRACT = {
    "task": TASK,
    "joints": JOINTS,
    "fps": FPS,
    "units": "absolute radians",
    "camera": {IMAGE: CAM},
}
CARD = """---
library_name: lerobot
tags:
- smolvla
- robotics
base_model: lerobot/smolvla_base
---

# DriveArm V2-7500

Frozen simulation-only SO-101 policy. LeRobot 0.4.4, FP32, one 320 × 200 RGB view,
six measured positions in radians and the instruction “Steer the vehicle along the road.”
Use the supplied processors once. Predict 50 absolute joint targets per joint and
execute only the first six-vector for 100 ms. Joint order is _1 through _6.
See drivearm.json. Validate the nested SmolVLM text dtype as FP32 before execution.
No physical hardware use.
"""


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def hashes():
    check(
        digest(MANIFEST)
        == "78a60a07cc07ab7fe1e19ee400f68e2b52e76a21f65aa214549ae4702af860fa",
        "Wrong checkpoint manifest",
    )
    manifest = json.loads(MANIFEST.read_text())
    result = {k: manifest["sha256"]["pretrained_model/" + k] for k in FILES}
    check(
        manifest["step"] == 7500 and result["model.safetensors"] == SHA,
        "Wrong checkpoint",
    )
    return result


def audit():
    from safetensors.numpy import save

    info = json.loads((META / "info.json").read_text())
    check(
        (info["fps"], info["total_frames"], info["total_episodes"]) == (10, 16444, 84),
        "Wrong training set",
    )
    check(info["features"][IMAGE]["shape"] == [200, 320, 3], "Image shape")
    stats = json.loads((META / "stats.json").read_text())
    expected = hashes()
    tensors = {
        f"{name}.{k}": np.array(v, dtype=np.float32)
        for name, s in stats.items()
        for k, v in s.items()
    }
    for name in (STATE, ACTION):
        check(
            info["features"][name]["names"] == JOINTS
            and np.all(tensors[name + ".std"] > 0),
            "Invalid joint contract",
        )
    check(all(np.isfinite(v).all() for v in tensors.values()), "Invalid stats")
    state_hash = hashlib.sha256(save(tensors)).hexdigest()
    check(
        all(expected[k] == state_hash for k in FILES[3:5]),
        "Processor statistics mismatch",
    )
    print("Verified dataset and both normalization hashes", len(tensors), state_hash)
    return expected


def portable(cfg, pre, post):
    check(
        cfg["type"] == "smolvla"
        and (cfg["chunk_size"], cfg["n_action_steps"], cfg["n_obs_steps"])
        == (50, 1, 1),
        "Policy shape",
    )
    check(
        cfg["input_features"]
        == {
            CAM: {"shape": [3, 200, 320], "type": "VISUAL"},
            STATE: {"shape": [6], "type": "STATE"},
        }
        and cfg["output_features"] == {ACTION: {"shape": [6], "type": "ACTION"}},
        "Feature mapping",
    )
    check(
        not any(
            cfg[k]
            for k in (
                "use_amp",
                "use_peft",
                "adapt_to_pi_aloha",
                "use_delta_joint_actions_aloha",
                "load_vlm_weights",
            )
        ),
        "Incompatible policy options",
    )
    check(cfg["normalization_mapping"] == NORM, "Normalization")
    steps = pre["steps"]
    check(
        [s["registry_name"] for s in steps]
        == [
            "rename_observations_processor",
            "to_batch_processor",
            "smolvla_new_line_processor",
            "tokenizer_processor",
            "device_processor",
            "normalizer_processor",
        ],
        "Unexpected preprocessing",
    )
    check(steps[0]["config"]["rename_map"] == {IMAGE: CAM}, "Camera")
    tok = steps[3]["config"]
    check(
        tok["max_length"] == cfg["tokenizer_max_length"] == 48
        and tok["task_key"] == "task",
        "Language",
    )
    check(
        [s["registry_name"] for s in post["steps"]]
        == ["unnormalizer_processor", "device_processor"],
        "Postprocessing",
    )
    for s, name in zip((steps[-1], post["steps"][0]), FILES[3:5], strict=True):
        check(s["state_file"] == name and s["config"]["norm_map"] == NORM, "State file")
    # Remove machine-specific references only in the staged copy.
    cfg.update(
        pretrained_path=None, vlm_model_name=VLM, repo_id=None, push_to_hub=False
    )
    tok["tokenizer_name"] = VLM
    for obj in (cfg, pre, post):
        check(
            not re.search(
                r'"/|token_[A-Za-z0-9]{20}|hf_[A-Za-z0-9]{20}|https?://',
                json.dumps(obj),
            ),
            "Review nonportable metadata",
        )
    return cfg, pre, post


def stage(folder):
    expected = audit()
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    dest = ROOT / "hub"
    check(not dest.exists(), "Release already present, refusing replacement")
    for k in FILES:
        check(digest(folder / k) == expected[k], "Wrong file " + k)
    configs = portable(*(json.loads((folder / k).read_text()) for k in FILES[:3]))
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        out = Path(tmp) / "hub"
        out.mkdir()
        for k, obj in zip(
            (*FILES[:3], "drivearm.json"), (*configs, CONTRACT), strict=True
        ):
            (out / k).write_text(json.dumps(obj, indent=2) + "\n")
        (out / "README.md").write_text(CARD)
        for k in FILES[3:]:
            shutil.copyfile(folder / k, out / k)
            check(digest(out / k) == expected[k], "Copy verification failed")
        out.rename(dest)
    print("Local staging complete. No upload.")


def catalog(repo, revision):
    check(
        re.fullmatch(r"[\w.-]+/[\w.-]+", repo)
        and re.fullmatch("[0-9a-f]{40}", revision),
        "Expected repository and immutable commit",
    )
    return dict(
        policy_repo_id=repo,
        policy_revision=revision,
        state_dim=6,
        action_dim=6,
        output_space="absolute",
        camera_slots=["camera1"],
        playground_kind="vla",
        dataset_type="lerobot-dataset-v3",
        control_rate_hz=10,
    )


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument(
        "--stage", type=Path, help="Verified original pretrained_model directory"
    )
    p.add_argument("--catalog", nargs=2, metavar=("REPO", "REVISION"))
    a = p.parse_args()
    if a.stage:
        stage(a.stage)
    elif a.catalog:
        print(json.dumps(catalog(*a.catalog), indent=2))
    else:
        audit()
