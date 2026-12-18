"""Export the original PR #16 human drive with aligned motor labels. Local only."""

import argparse
import hashlib
import os
import json
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np

import teaching as t

SOURCE = Path("outputs/finger/drive-1797592481328213084.npz")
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


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_source(base):
    n = len(base["rgb"])
    require(
        n >= 2 and base["rgb"].shape == (n, 200, 320, 3) and base["rgb"].dtype == np.uint8,
        "Expected road RGB frames",
    )
    require(
        base["valid"].shape == (n,) and base["valid"].all() and not base["stopped"].any(),
        "Tracking gap or stopped interval",
    )
    steps = n * t.HOLD
    require(np.array_equal(base["obs_index"], np.arange(n) * t.HOLD), "Missing frame")
    require(base["time"].shape == (steps + 1,), "Missing terminal state")
    np.testing.assert_allclose(base["time"], np.arange(steps + 1) * t.DT, atol=1e-8, rtol=0)
    for k in ("arm_q", "arm_dq"):
        require(base[k].shape == (steps + 1, 6) and np.isfinite(base[k]).all(), k)
    np.testing.assert_array_equal(base["arm_q"], base["qpos"][:, 7:13])
    np.testing.assert_array_equal(base["arm_dq"], base["qvel"][:, 6:12])
    require(not base["force"][:, :6].any(), "Arm active during teaching")
    require(base["gap"].max() < 0.001, "Grasp separation")


def labels(base, active, mode, m):
    """The terminal state supplies the final target, never another observation."""
    idx = base["obs_index"]
    np.testing.assert_allclose(active["time"], base["time"], atol=1e-8, rtol=0)
    np.testing.assert_array_equal(active["propulsion"], base["propulsion"])
    require(not active["force"][:, -1].any() and active["gap"].max() < 0.001, "Invalid active run")
    u = active["ctrl"][:, :6]
    targets = u[idx]
    np.testing.assert_array_equal(u, np.repeat(targets, t.HOLD, axis=0))
    future = base["arm_q"][idx + t.HOLD]
    first = 0 if mode == "direct" else 1
    np.testing.assert_array_equal(targets[:, first:], future[:, first:])
    require(
        np.all((targets >= m.actuator_ctrlrange[:6, 0]) & (targets <= m.actuator_ctrlrange[:6, 1])),
        "Targets outside motor bounds",
    )
    return targets.astype(np.float32)


def write(root, base, actions):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset.create(
        repo_id=REPO,
        root=root,
        robot_type="so101_follower",
        fps=FPS,
        features=FEATURES,
        use_videos=False,
    )
    add_episode(ds, base, actions)
    ds.finalize()


def add_episode(ds, base, actions):
    for i, j in enumerate(base["obs_index"]):
        ds.add_frame(
            {
                IMAGE: base["rgb"][i],
                STATE: base["arm_q"][j].astype(np.float32),
                ACTION: actions[i],
                "task": TASK,
            }
        )
    ds.save_episode()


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


def validate(root, base, actions):
    """Read every row through LeRobot, including RGB decoding and boundary metadata."""
    ds = read(root)
    n = len(actions)
    require(len(ds) == n and ds.num_episodes == 1 and ds.fps == FPS, "Episode length or rate")
    require(ds.meta.info["codebase_version"] == "v3.0", "LeRobot version")
    require(
        set(ds.features)
        == set(FEATURES) | {"timestamp", "frame_index", "episode_index", "index", "task_index"},
        "Unexpected field",
    )
    ep = ds.meta.episodes[0]
    require(
        (ep["dataset_from_index"], ep["dataset_to_index"], ep["length"]) == (0, n, n),
        "Episode bounds",
    )
    states = base["arm_q"][base["obs_index"]].astype(np.float32)
    decoded = []
    for key in (STATE, ACTION):
        require(ds.features[key]["names"] == JOINTS, "Joint order")
    for i in range(n):
        row = ds[i]
        require(
            row["task"] == TASK
            and int(row["episode_index"]) == int(row["task_index"]) == 0
            and int(row["index"]) == int(row["frame_index"]) == i,
            "Frame metadata",
        )
        require(abs(float(row["timestamp"]) - i / FPS) < 1e-5, "Timestamp")
        rgb = row[IMAGE].numpy()
        require(rgb.shape == (3, 200, 320) and rgb.min() >= 0 and rgb.max() <= 1, "Image range")
        np.testing.assert_array_equal(np.rint(rgb.transpose(1, 2, 0) * 255), base["rgb"][i])
        for key, ref in [(STATE, states), (ACTION, actions)]:
            value = row[key].numpy()
            require(value.dtype == np.float32 and value.shape == (6,), "Joint feature")
            np.testing.assert_array_equal(value, ref[i])
        decoded.append(row[ACTION].numpy())
    check_stats(ds, STATE, states)
    check_stats(ds, ACTION, actions)
    return np.stack(decoded)


def export(source, root, mode):
    require(not root.exists(), f"Choose a new output directory. Already exists: {root}")
    base = load(source)
    require(
        "layout" not in base,
        "Use collect.py for course recordings to preserve split and replay checks",
    )
    check_source(base)
    m = t.build()
    report = {"source_sha256": digest(source), "label": mode, "frames": len(base["rgb"])}
    choices = {}
    # Recompute corrections from this recording so a stale sidecar cannot supply labels.
    runs, _ = t.reproduce(m, base)
    for name in ("direct", "corrected"):
        path = source.with_suffix(f".{name}.npz")
        active = load(path)
        choices[name] = labels(base, active, name, m)
        np.testing.assert_allclose(
            active["ctrl"][:, :6], runs[name]["ctrl"][:, :6], rtol=0, atol=1e-6
        )
        report[name] = dict(sha256=digest(path), **t.metrics(m, base, active))
    actions = choices[mode]
    write(root, base, actions)
    decoded = validate(root, base, actions)
    played = t.run(m, arm=decoded, speed=base["propulsion"])
    report["decoded_replay"] = t.metrics(m, base, played)
    verify_replay(played, runs[mode])
    require(report["decoded_replay"]["limit_violations"] == 0, "Replay exceeded joint limits")
    result = json.dumps(report, indent=2, allow_nan=False)
    (root.parent / (root.name + ".validation.json")).write_text(result + "\n")
    print(result)


def verify_replay(played, reference):
    require(not played["force"][:, -1].any() and played["gap"].max() < 0.001, "Playback assistance")
    np.testing.assert_allclose(played["angle"], reference["angle"], rtol=0, atol=0.001)
    np.testing.assert_allclose(played["qpos"][:, :2], reference["qpos"][:, :2], rtol=0, atol=0.002)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--labels", choices=["direct", "corrected"], default="corrected")
    args = parser.parse_args()
    export(args.source, args.output, args.labels)
