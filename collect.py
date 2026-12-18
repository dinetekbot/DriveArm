"""Replay admission and grouped official LeRobot v3 export for human courses."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import human_dataset as hd
from roads import Road, FINISH, SPLITS, LEGACY, TRAFFIC
import teaching as t


def lane_metrics(road, run):
    """Measure both stages independently, including the original v1 acceptance rule."""
    q = run["qpos"]
    w, x, y, z = q[:, 3:7].T
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    left = np.column_stack((np.cos(yaw), np.sin(yaw)))
    forward = np.column_stack((np.sin(yaw), -np.cos(yaw)))
    center = road.lateral(q[:, :2])
    tires = {}
    for name, (side, end) in t.vehicle.CORNERS.items():
        xy = q[:, :2] + side * t.vehicle.TRACK / 2 * left - end * t.vehicle.BASE / 2 * forward
        lateral = road.lateral(xy)
        margin = road.width - abs(lateral)
        outside = np.flatnonzero(margin <= 0)
        info = dict(min_clearance_mm=float(1000 * margin.min()), outside_samples=len(outside))
        if len(outside):
            first = outside[0]
            info.update(
                first_s=round(float(first * t.DT), 3),
                boundary=(
                    "right edge"
                    if lateral[first] < 0
                    else ("divider" if road.traffic == TRAFFIC else "left edge")
                ),
            )
        if road.traffic == LEGACY:
            # Reproduce the exact v1 nearest-grid-point test for historical reports.
            delta = xy[::10, None] - road.center
            hits = np.flatnonzero((delta**2).sum(axis=2).min(axis=1) >= road.width**2)
            info["legacy_first_s"] = round(float(hits[0] * 10 * t.DT), 3) if len(hits) else None
        tires[name] = info
    return dict(
        progress_m=float(road.locate(q[-1, :2])[0]),
        center_mae_m=float(abs(center).mean()),
        center_peak_m=float(abs(center).max()),
        tires=tires,
    )


def require_lane(road, metrics, stage):
    key = "legacy_first_s" if road.traffic == LEGACY else "first_s"
    events = [
        (item[key], name) for name, item in metrics["tires"].items() if item.get(key) is not None
    ]
    if events:
        when, name = min(events)
        raise ValueError(f"Tire outside lane during {stage}: {name} at {when:.3f} s")
    return metrics["progress_m"]


def check_path(road, run):
    return require_lane(road, lane_metrics(road, run), "path")


def gate(stats):
    hd.require(
        stats["peak_teacher_Nm"] == 0
        and stats["limit_violations"] == 0
        and stats["gap_mm"] < 1
        and stats["wheel_mae_rad"] <= 0.01
        and stats["xy_peak_mm"] <= 50
        and np.isfinite(stats["peak_arm_Nm"]),
        "Active replay outside tolerance",
    )


def assess(path, m=None):
    report = dict(accepted=False)
    actions = None
    try:
        data = hd.load(path)
        road = Road.restore(data)
        report.update(road.metadata())
        if m is None:
            m = t.build(road)
        runs, _ = t.reproduce(m, data)
        corrected = runs["corrected"]
        actions = hd.labels(data, corrected, "corrected", m)
        played = t.run(m, arm=actions, speed=data["propulsion"])
        stats = t.metrics(m, data, played)
        json.dumps(stats, allow_nan=False)
        report.update(frames=len(actions), replay=stats)
        report["teaching_lane"] = lane_metrics(road, data)
        report["active_lane"] = lane_metrics(road, played)
        hd.check_source(data)
        hd.verify_replay(played, corrected)
        gate(stats)
        hd.require(
            require_lane(road, report["teaching_lane"], "teaching") >= FINISH, "Incomplete course"
        )
        hd.require(
            require_lane(road, report["active_lane"], "active replay") >= FINISH - 0.05,
            "Replay short of finish",
        )
        report["accepted"] = True
    except (ValueError, AssertionError, RuntimeError, KeyError, IndexError, OSError) as exc:
        report["reason"] = str(exc)[:220]
    return report, actions


def save_report(path, report):
    path.with_suffix(".quality.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


def register(groups, fingerprints, report, data):
    # Ignore container timestamps, camera pixels and road tags when checking copies.
    h = hashlib.sha256()
    for key in ("arm_q", "propulsion"):
        h.update(data[key].tobytes())
    token = h.hexdigest()
    hd.require(token not in fingerprints, "Duplicate physical trajectory")
    fingerprints.add(token)
    group = groups.setdefault(report["layout"], dict(split=report["split"], episodes=[]))
    hd.require(group["split"] == report["split"], "Cross-split layout")
    return group


def export(folder, root, *, train_only=False):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.utils import write_info

    root.mkdir(parents=True, exist_ok=False)
    groups, fingerprints, rejected = {}, set(), {}
    writers = {}
    for path in sorted(folder.glob("drive-*.npz")):
        if path.stem.endswith((".corrected", ".direct")):
            continue
        with np.load(path, allow_pickle=False) as raw:
            if str(raw.get("traffic", LEGACY)) != TRAFFIC:
                rejected[path.name] = "Different traffic configuration"
                continue
            if train_only and str(raw["split"]) != "train":
                continue
        print("Checking", path.name, flush=True)
        report, actions = assess(path)
        if not report["accepted"]:
            rejected[path.name] = report["reason"]
            continue
        data = hd.load(path)
        group = register(groups, fingerprints, report, data)
        split = report["split"]
        if split not in writers:
            writers[split] = LeRobotDataset.create(
                repo_id=f"drivearm/{split}",
                root=root / split,
                robot_type="so101_follower",
                fps=hd.FPS,
                features=hd.FEATURES,
                use_videos=False,
            )
        ds = writers[split]
        report.update(
            file=path.name,
            episode=ds.meta.total_episodes,
            sha256=hd.digest(path),
            target_hash=hashlib.sha256(actions.tobytes()).hexdigest(),
        )
        group["episodes"].append(report)
        hd.add_episode(ds, data, actions)
    for split, writer in writers.items():
        writer.finalize()
        # LeRobot 0.4.4 initially labels every new root as train.
        writer.meta.info["splits"] = {split: f"0:{writer.meta.total_episodes}"}
        write_info(writer.meta.info, root / split)
        ds = LeRobotDataset(f"drivearm/{split}", root=root / split, video_backend="pyav")
        hd.require(ds.meta.info["splits"] == {split: f"0:{ds.num_episodes}"}, "Split metadata")
        for group in groups.values():
            if group["split"] != split:
                continue
            for entry in group["episodes"]:
                i = entry["episode"]
                ep = ds.meta.episodes[i]
                start, stop = ep["dataset_from_index"], ep["dataset_to_index"]
                hd.require(stop - start == entry["frames"], "Episode boundary")
                raw = hd.load(folder / entry["file"])
                targets = []
                for j in range(stop - start):
                    row = ds[start + j]
                    hd.require(
                        int(row["episode_index"]) == i
                        and int(row["frame_index"]) == j
                        and abs(float(row["timestamp"]) - j / hd.FPS) < 1e-5,
                        "Alignment",
                    )
                    np.testing.assert_array_equal(
                        np.rint(row[hd.IMAGE].numpy().transpose(1, 2, 0) * 255), raw["rgb"][j]
                    )
                    np.testing.assert_array_equal(
                        row[hd.STATE].numpy(), raw["arm_q"][j * t.HOLD].astype("f")
                    )
                    targets.append(row[hd.ACTION].numpy())
                hd.require(
                    hashlib.sha256(np.stack(targets).tobytes()).hexdigest() == entry["target_hash"],
                    "Replay labels changed",
                )
    result = dict(groups=groups, rejected=rejected, available=sorted(writers), train_only=train_only)
    (root / "manifest.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Validated splits", sorted(writers), "layouts", len(groups), "rejected", rejected)
    if train_only:
        hd.require(set(writers) == {"train"}, "Need accepted train courses")
    else:
        hd.require(set(writers) == set(SPLITS), "Need accepted train and eval courses")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("outputs/courses"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--train-only", action="store_true", help="Export training drives only, leaving evaluation drives untouched")
    parser.add_argument(
        "--inspect", type=Path, nargs="+", help="Read-only replay and tire diagnostics"
    )
    args = parser.parse_args()
    if args.inspect:
        reports = [
            dict(file=path.name, **assess(path)[0])
            for path in args.inspect
            if not path.stem.endswith((".corrected", ".direct"))
        ]
        print(json.dumps(reports, indent=2, allow_nan=False))
    elif args.output is not None:
        export(args.folder, args.output, train_only=args.train_only)
    else:
        parser.error("Choose --inspect or --output")
