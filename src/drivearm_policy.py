"""DriveArm SmolVLA contract, shared by Colab and offline evaluation."""

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import json
from pathlib import Path
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, SmolVLAConfig
from policy_data import IMAGE, STATE, ACTION, TASK, JOINTS, require

CAM = "observation.images.camera1"
MAP = {IMAGE: CAM}
CONTRACT = dict(joints=JOINTS, fps=10, units="absolute radians", camera=MAP, task=TASK)


def validate_config(cfg):
    require(
        isinstance(cfg, SmolVLAConfig)
        and set(cfg.input_features) == {CAM, STATE}
        and tuple(cfg.input_features[CAM].shape) == (3, 200, 320)
        and tuple(cfg.input_features[STATE].shape) == (6,)
        and tuple(cfg.action_feature.shape) == (6,)
        and cfg.chunk_size == 50
        and cfg.n_action_steps == 1
        and not cfg.adapt_to_pi_aloha
        and not cfg.use_delta_joint_actions_aloha,
        "Expected DriveArm one-camera absolute 50 x 6 policy",
    )


def load(folder, device="cpu", tokenizer=None):
    folder = Path(folder)
    if tokenizer is None:
        require(
            json.loads((folder / "drivearm.json").read_text()) == CONTRACT, "Wrong motor contract"
        )
        tokenizer = folder / "tokenizer"
    cfg = PreTrainedConfig.from_pretrained(folder)
    validate_config(cfg)
    cfg.device = device
    cfg.load_vlm_weights = False
    cfg.vlm_model_name = str(tokenizer.resolve())
    model = SmolVLAPolicy.from_pretrained(folder, config=cfg, strict=True).eval()
    require(all(p.device.type == device and p.dtype == torch.float32 for p in model.parameters()),
            "Expected FP32 model parameters on the selected device")
    pre, post = make_pre_post_processors(
        cfg,
        pretrained_path=folder,
        preprocessor_overrides={
            "device_processor": {"device": device},
            "normalizer_processor": {"device": device},
            "tokenizer_processor": {"tokenizer_name": cfg.vlm_model_name},
        },
        postprocessor_overrides={
            "unnormalizer_processor": {"device": device},
            "device_processor": {"device": "cpu"},
        },
    )
    require(pre.steps[0].rename_map == MAP, "Missing road camera mapping")
    return model, pre, post


@torch.inference_mode()
def predict(bundle, image, state):
    model, pre, post = bundle
    batch = pre({IMAGE: image, STATE: state, "task": TASK})
    require(
        CAM in batch and IMAGE not in batch and batch[CAM].shape == (1, 3, 200, 320),
        "Invalid camera mapping",
    )
    device = next(model.parameters()).device
    require(all(x.device == device for x in batch.values() if torch.is_tensor(x)),
            "Preprocessed tensors and model must share a device")
    model.reset()
    normalized = model.predict_action_chunk(batch)
    actions = post(normalized).cpu()
    require(
        actions.shape == (1, 50, 6) and torch.isfinite(actions).all().item(), "Invalid action chunk"
    )
    return actions[0].numpy()
