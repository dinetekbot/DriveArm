"""Select human variants of stress cases and summarize small quality sidecars."""
import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import sys

from stress_suite import suite

BANK = {c.name: c for c in suite()}
VISUAL = ("dim", "sun", "warm", "grain", "yellow", "hedge", "shadows", "bright", "flat", "dusk")
FIELDS = ("light", "sun", "surface", "texture", "stripes", "scenery", "shadows", "brightness", "contrast")
FOLDER = Path("outputs/courses")


def recording_environment():
    """Use the existing desktop environment even from an activated SDK shell."""
    env = Path(__file__).resolve().parents[1] / "outputs/finger/venv"
    python = env / "bin/python"
    if not python.is_file():
        raise SystemExit("Missing MediaPipe environment. Follow docs/guides/FINGER.md first.")
    os.environ.setdefault("MUJOCO_GL", "egl")
    if Path(sys.prefix).resolve() != env.resolve():
        os.execv(str(python), [str(python), *sys.argv])


def options(p):
    p.add_argument("--scenario", choices=BANK)
    p.add_argument("--level", type=int, choices=range(4))
    p.add_argument("--visual", choices=("clear", *VISUAL))
    for key in ("offset", "heading", "mass", "friction", "steering", "wheelbase"):
        p.add_argument("--" + key, type=float)


def select(args):
    c = BANK[args.scenario]
    changes = {k: getattr(args, k) for k in ("speed", "offset", "heading", "mass",
               "friction", "steering", "wheelbase", "level", "seed") if getattr(args, k) is not None}
    if args.road:
        changes["kind"] = args.road
    if args.visual:
        look = BANK.get(args.visual, BANK["control"])
        changes.update({k: getattr(look, k) for k in FIELDS})
    c = replace(c, **changes)
    c.check()
    return c


def manifest(folder):
    rows = {name: dict(preset=asdict(c), accepted_train=0, rejected_train=0,
                       eval_count=0, attempts=[]) for name, c in BANK.items()}
    pending = []
    for path in sorted(folder.glob("drive-*.npz")):
        if path.stem.endswith((".direct", ".corrected")):
            continue
        sidecar = path.with_suffix(".quality.json")
        if not sidecar.exists():
            pending.append(path.name)
            continue
        r = json.loads(sidecar.read_text())
        if "scenario_json" not in r:
            if not r.get("accepted"):
                pending.append(path.name)
            continue
        config = json.loads(r["scenario_json"])
        row = rows[config["name"]]
        key = "eval_count" if r["split"] == "eval" else (
            "accepted_train" if r["accepted"] else "rejected_train")
        row[key] += 1
        row["attempts"].append(dict(file=path.name, config=config,
            **{k: r[k] for k in ("split", "layout", "accepted", "reason", "frames", "replay",
                                 "teaching_lane", "active_lane") if k in r}))
    return dict(scenarios=rows, unclassified_or_missing_report=pending)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--level", type=int, choices=range(4))
    p.add_argument("--manifest", type=Path)
    p.add_argument("--folder", type=Path, default=FOLDER)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--next", action="store_true")
    mode.add_argument("--record", metavar="ID_OR_next")
    args = p.parse_args()
    if args.record:
        recording_environment()
    if args.prepare or args.next or args.record:
        import v2
        v2.manage(args)
        raise SystemExit
    if args.manifest:
        args.manifest.write_text(json.dumps(manifest(args.folder), indent=2, allow_nan=False)+"\n")
    for c in BANK.values():
        if args.level is None or c.level == args.level:
            print(f"L{c.level} {c.name:17} {c.kind:9} {c.length:2}m {c.speed:.2f}m/s")
