"""V2 plan checks and attempt accounting. No scene construction or policy loading."""
import csv
from collections import Counter
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path

PLAN = Path("docs/v2_plan.csv")
FOLDER = Path("outputs/courses-v2")
TARGET = Path("outputs/v2-curriculum.json")
BEHAVIOR = {
    "long": "Maintain lane center through the extended section without cumulative drift.",
    "curve": "Follow changing curvature and unwind steering on exit without cutting across the divider.",
    "visual": "Track the right lane using its boundaries despite the altered appearance.",
    "dynamics": "Adjust turn timing to the changed response or speed and avoid overcorrection.",
    "recovery": "Correct the initial error smoothly, then hold the lane center.",
    "combined": "Resolve the initial or vehicle challenge while tracking the visible right lane.",
}
CRITERIA = ("Valid 10 Hz tracking throughout, passive arm and grasp gap <1 mm. "
            "Finish in the right lane with positive four-tire corner margins throughout teaching "
            "and calibrated six-target replay. Replay within 5 cm of finish or farther, "
            "wheel MAE <=0.01 rad, peak XY difference <=50 mm, zero teacher torque, "
            "no joint violations and finite torque. No duplicate trajectory.")


def recipes(path=PLAN):
    from curriculum import BANK, FIELDS, VISUAL
    with path.open() as stream:
        for r in csv.DictReader(stream):
            if None in r or None in r.values() or r["skill"] not in BEHAVIOR:
                raise ValueError(r)
            c = BANK[r["preset"]]
            look = r["visual"] or (c.name if c.name in VISUAL else "clear")
            style = BANK["control" if look == "clear" else look]
            changes = {k: float(r[k]) for k in ("peak", "offset", "heading", "mass",
                       "friction", "steering", "wheelbase", "speed") if r[k]}
            changes.update({k: getattr(style, k) for k in FIELDS})
            c = replace(c, kind=r["kind"], seed=int(r["seed"]),
                        level=3 if r["skill"] == "combined" else c.level, **changes)
            c.check()
            yield r["id"], r["skill"], look, c


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def center_hash(road):
    return hashlib.sha256(road.center.round(6).astype("<f8").tobytes()).hexdigest()


def signature(case):
    # Ignore labels, difficulty and split. Retain every physical setting and seed.
    return digest({k: float(v) if k != "kind" else v for k, v in asdict(case).items()
                   if k not in ("name", "level")})


def reserved():
    from stress import Case, Course, roads
    from stress_suite import suite
    layouts, paths, configs = set(), set(), set()
    plan = json.loads(Path("outputs/stress/plan.json").read_text())["scenarios"]
    if [asdict(c) for c in suite()] != [entry["config"] for entry in plan]:
        raise ValueError("Evaluation definitions changed")
    for entry in plan:
        c = Case(**entry["config"])
        r = Course(c)
        if r.id != entry["layout"]:
            raise ValueError("Evaluation geometry changed")
        layouts.add(r.id)
        paths.add(center_hash(r))
        configs.add(signature(c))
    with Path("outputs/autonomy/trials.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["split"] == "eval":
                road = roads.Road(row["kind"], "eval", int(row["seed"]))
                if road.id != row["layout"]:
                    raise ValueError("Archived layout mismatch")
                paths.add(center_hash(road))
                layouts.add(road.id)
    return layouts, paths, configs


def compile_plan():
    from stress import Course, BASE, TRACK, TIRE, np
    layouts, paths, configs = reserved()
    old = json.loads(Path("outputs/lerobot/right-v2-01/manifest.json").read_text())["groups"]
    used, rows = set(old), {}
    for key, skill, look, c in recipes():
        road = Course(c, "train")
        center = center_hash(road)
        if (road.id in layouts or center in paths or signature(c) in configs
                or road.id in used or key in rows):
            raise ValueError(f"Duplicate or reserved configuration {key}")
        used.add(road.id)
        # Project the four upright tire rectangles at the initial free-joint pose.
        a = math.radians(c.heading)
        left = np.array([math.cos(a), math.sin(a)])
        front = np.array([math.sin(a), -math.cos(a)])
        corners = [[c.offset, 0] + s * (TRACK/2 + x*.038)*left
                   + e * (BASE*c.wheelbase/2 + y*TIRE)*front
                   for s in (-1,1) for e in (-1,1) for x in (-1,1) for y in (-1,1)]
        margin = float(road.width - abs(road.lateral(np.array(corners))).max())
        if margin <= 0:
            raise ValueError(f"Unsafe spawn {key}")
        rules = CRITERIA
        if skill == "recovery":
            rules += " Both runs must hold the human recovery limits for 1 s. See docs/guides/V2_COLLECTION.md. Precision 8 cm / 4 degrees is scored separately."
        expected = BEHAVIOR[skill] + f" Follow the {c.kind} course to {c.length} m at {c.speed:g} m/s."
        if c.offset or c.heading:
            expected += f" Start {c.offset:+g} m and {c.heading:+g} degrees from center (positive left)."
        rows[key] = dict(id=key, skill=skill, visual=look, config=asdict(c), split="train",
                         traffic=road.traffic, layout=road.id, center_sha256=center,
                         config_sha256=signature(c), width_m=2*road.width,
                         initial_clearance_m=margin, required_turn_rad=math.atan(BASE*c.wheelbase*road.curvature),
                         peak_drive_rad_s=c.speed*(1+math.tan(.36)*TRACK/(2*BASE))/TIRE,
                         estimated_frames=math.ceil(10*(c.length/c.speed+c.speed/1.8)),
                         behavior=expected, acceptance=rules,
                         command=f"python3 src/curriculum.py --record {key}")
    if not rows:
        raise ValueError("Empty curriculum")
    result = dict(recipe_hash=digest(PLAN.read_text()), reserved_layouts=len(layouts),
                  reserved_paths=len(paths), reserved_configs=len(configs), demonstrations=rows)
    if TARGET.exists():
        previous = json.loads(TARGET.read_text())["demonstrations"]
        for key, attempts in progress(previous)["attempts"].items():
            if attempts and previous[key] != rows.get(key):
                raise ValueError(f"Preserve attempted ID {key}. Add a new ID instead.")
    TARGET.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    with TARGET.with_suffix(".csv").open("w", newline="") as out:
        for i, row in enumerate(rows.values()):
            flat = {**row, **row["config"]}
            del flat["config"]
            if not i:
                writer = csv.DictWriter(out, fieldnames=flat)
                writer.writeheader()
            writer.writerow(flat)
    return rows


def progress(rows, folder=FOLDER):
    attempts = {key: [] for key in rows}
    accepted, seen, pending = {}, set(), []
    frames, counts = Counter(), Counter()
    for path in sorted(folder.glob("drive-*.npz")):
        if path.stem.endswith((".direct", ".corrected")):
            continue
        report = path.with_suffix(".quality.json")
        if not report.exists():
            pending.append(path.name)
            continue
        r = json.loads(report.read_text())
        # A verified calibration rerun can supersede a rejection without
        # overwriting the original assessment or counting an ID twice.
        revision = path.with_suffix(".delay50.quality.json")
        if path.with_suffix(".recovery2.quality.json").exists():
            revision = path.with_suffix(".recovery2.quality.json")
        if revision.exists() and not r["accepted"]:
            revised = json.loads(revision.read_text())
            if (revised.get("calibration") == "shoulder-delay50ms-5pass"
                    and revised.get("file") == path.name
                    and revised.get("demo_id") == r.get("demo_id")
                    and revised.get("trajectory") == r.get("trajectory")
                    and revised["accepted"]):
                report, r = revision, revised
        key = r.get("demo_id")
        if key not in rows:
            pending.append(path.name)
            continue
        row = rows[key]
        valid = (r.get("split") == "train" and r.get("layout") == row["layout"]
                 and json.loads(r.get("scenario_json", "{}")) == row["config"])
        token = r.get("trajectory")
        eligible = bool(valid and r["accepted"] and token and token not in seen and key not in accepted)
        if eligible:
            seen.add(token)
            accepted[key] = path.name
            frames[row["skill"]] += r["frames"]
            counts[row["skill"]] += 1
        attempts[key].append(dict(file=path.name, counted=eligible,
            status="accepted" if eligible else "rejected" if not r["accepted"] else "excluded",
            reason=r.get("reason", "" if eligible else "duplicate or metadata mismatch"),
            frames=r.get("frames", 0), seconds=r.get("frames", 0)/10,
            quality=report.name))
    targets = Counter(r["skill"] for r in rows.values())
    estimates = Counter()
    for row in rows.values():
        estimates[row["skill"]] += row["estimated_frames"]
    balance = {k: dict(target=n, accepted=counts[k], frames=frames[k],
                       expected_frames=estimates[k], frame_share=frames[k]/max(1,sum(frames.values())))
               for k,n in targets.items()}
    weights = {item["file"]: 1/item["frames"] for group in attempts.values()
               for item in group if item["counted"]}
    return dict(next_id=next((k for k in rows if k not in accepted), None),
                attempt_counts=Counter(a["status"] for items in attempts.values() for a in items),
                covered_presets=sorted({rows[k]["config"]["name"] for k in accepted}),
                covered_levels=Counter(rows[k]["config"]["level"] for k in accepted),
                accepted=accepted, attempts=attempts, pending=pending, balance=balance,
                per_frame_weight=weights)


def balanced_starts(status):
    """Candidate loss anchors, never a subsampled time series."""
    groups = json.loads(Path("outputs/lerobot/right-v2-01/manifest.json").read_text())["groups"]
    counts = {"baseline/" + ep["file"]: ep["frames"] for group in groups.values()
              for ep in group["episodes"]}
    if len(counts) != 24 or sum(counts.values()) != 3565:
        raise ValueError("Unexpected baseline manifest")
    for key, attempts in status["attempts"].items():
        for attempt in attempts:
            if attempt["counted"]:
                counts[key + "/" + attempt["file"]] = attempt["frames"]
    # Spread equal numbers of start indices over all valid complete chunks.
    n = min(64, min(counts.values()) - 49)
    if n < 2:
        raise ValueError("Episode too short for complete action chunks")
    return {name: [round(i*(frames-50)/(n-1)) for i in range(n)] for name,frames in counts.items()}


def manage(args):
    if args.prepare:
        rows = compile_plan()
    else:
        plan = json.loads(TARGET.read_text())
        if plan["recipe_hash"] != digest(PLAN.read_text()):
            raise ValueError("Recipe changed. Run --prepare and review changes.")
        rows = plan["demonstrations"]
    status = progress(rows)
    status["balanced_chunk_starts"] = balanced_starts(status)
    Path("outputs/v2-progress.json").write_text(json.dumps(status, indent=2)+"\n")
    for skill, b in status["balance"].items():
        print(skill, b["accepted"], "/", b["target"], "frames", b["frames"])
    key = status["next_id"] if args.record in (None, "next") else args.record
    if key is None:
        print("Plan complete")
        return
    row = rows[key]
    print(key, row["behavior"], row["command"])
    if args.record:
        if key in status["accepted"]:
            raise ValueError("Already accepted")
        from stress import Course
        c = next(c for k, _, _, c in recipes() if k == key)
        road = Course(c, "train")
        layouts, paths, configs = reserved()
        if (road.id != row["layout"] or asdict(c) != row["config"] or road.id in layouts
                or center_hash(road) in paths or signature(c) in configs):
            raise ValueError("Plan mismatch or evaluation leakage")
        import drive
        try:
            drive.main((key, c))
        finally:
            updated = progress(rows)
            updated["balanced_chunk_starts"] = balanced_starts(updated)
            Path("outputs/v2-progress.json").write_text(json.dumps(updated, indent=2)+"\n")


def check_drive(road, run, metrics, stage, skill):
    """All measured samples, including the terminal sample. No steering inputs."""
    import numpy as np
    import teaching as t

    poses = run["tire_pose"]
    if poses.shape != (len(run["qpos"]), 4, 4) or not np.isfinite(poses).all():
        raise ValueError("Missing measured tire poses")
    for j, name in enumerate(t.vehicle.CORNERS):
        center, axis = poses[:, j, :2], poses[:, j, 2:]
        along = axis[:, ::-1] * [1, -1]
        # Distance to a polyline is 1-Lipschitz. Inspect the closest-risk corners
        # first and skip only states that provably cannot lower the minimum.
        bound = road.width - abs(road.lateral(center)) - math.hypot(.038, t.vehicle.TIRE)
        best = math.inf
        first = len(center)
        order = bound.argsort()
        for start in range(0, len(order), 256):
            ii = order[start:start+256]
            if bound[ii[0]] > max(0, best):
                break
            points = np.stack([center[ii] + s*.038*axis[ii] + e*t.vehicle.TIRE*along[ii]
                               for s in (-1,1) for e in (-1,1)])
            gap = road.width - abs(road.lateral(points.reshape(-1, 2))).reshape(4,-1).max(0)
            best = min(best, float(gap.min()))
            if (gap <= 0).any():
                first = min(first, int(ii[gap <= 0].min()))
        metrics["tires"][name]["min_corner_mm"] = best*1000
        if first < len(center):
            raise ValueError(f"{stage} {name} tire footprint outside at {first*t.DT:.3f}s")
    if skill == "recovery":
        from recovery_feedback import Recovery
        recovery = Recovery(road)
        recovery.update(run["qpos"])
        recovery.score(metrics, stage)
