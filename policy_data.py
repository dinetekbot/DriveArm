"""LeRobot feature contract and validation shared by export and inference."""

from pathlib import Path


import numpy as np

ROOT = Path("outputs/lerobot/human15")
REPO = "drivearm/human15"
TASK = "Steer the vehicle along the road."
IMAGE = "observation.images.road"
STATE = "observation.state"
ACTION = "action"
FPS = 10
JOINTS = [f"_{i}" for i in range(1, 7)]
FEATURES = {
    IMAGE: dict(dtype="image", shape=(200, 320, 3), names=["height", "width", "channels"]),
    STATE: dict(dtype="float32", shape=(6,), names=JOINTS),
    ACTION: dict(dtype="float32", shape=(6,), names=JOINTS),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(root):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    return LeRobotDataset(REPO, root=root, video_backend="pyav")


def check_stats(ds, key, values):
    stats = ds.meta.stats[key]
    mean, std = [np.asarray(stats[k]) for k in ("mean", "std")]
    require(mean.shape == std.shape == (6,) and (std > 0).all(), "Invalid normalization")
    for name, fn in [("mean", np.mean), ("std", np.std), ("min", np.min), ("max", np.max)]:
        np.testing.assert_allclose(
            stats[name], fn(values.astype(float), axis=0), rtol=2e-4, atol=1e-9
        )
    z = (values - mean) / (std + 1e-8)
    require(np.isfinite(z).all(), "Non-finite normalized values")
    np.testing.assert_allclose(z.mean(0), 0, atol=1e-4)
    np.testing.assert_allclose(z.std(0), 1, atol=0.003)
    np.testing.assert_allclose(z * (std + 1e-8) + mean, values, atol=1e-7)
