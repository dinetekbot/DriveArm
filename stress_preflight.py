"""Static and mechanical checks only, without loading a driving policy."""

from dataclasses import asdict
import csv
import json
from pathlib import Path

from stress import OUT, scene, clearance, BASE, TRACK, TIRE, t, mj, np
from stress_suite import suite


def manifest(cases):
    known = json.loads(Path("outputs/lerobot/right-v2-01/manifest.json").read_text())["groups"]
    OUT.mkdir(exist_ok=True, parents=True)
    plan = []
    checks = []
    for c in cases:
        r, m, d = scene(c)
        assert r.id not in known and d.ncon == 0
        initial = float(min(clearance(r, m, d)[1]))
        assert initial > 0
        assert not d.warning.number.any()
        max_speed = c.speed * (1 + np.tan(0.36) * TRACK / (2 * BASE)) / TIRE
        assert max_speed <= m.actuator("drive_rl").ctrlrange[1]
        turn = np.arctan(BASE * c.wheelbase * r.curvature)
        assert turn < 0.36
        assert m.opt.disableactuator == 1 << t.TEACHER
        assert m.ngeom < 10000
        plan.append(
            dict(
                config=asdict(c),
                layout=r.id,
                width_m=2 * r.width,
                max_curvature=r.curvature,
                mechanical_limit=r.max_k,
            )
        )
        checks.append(
            dict(
                scenario=c.name,
                level=c.level,
                layout=r.id,
                start_clearance_m=initial,
                mass_kg=float(m.body_mass.sum()),
                steering_required_rad=turn,
                max_drive_rad_s=max_speed,
                initial_contacts=d.ncon,
                initial_gap_mm=1000
                * np.linalg.norm(d.site("hand_site").xpos - d.site("peg_site").xpos),
                camera_width=320,
                camera_height=200,
            )
        )
    assert len(set(c.name for c in cases)) == len(cases)
    obj = dict(
        split="evaluation only", checkpoint=5000, torch_seed=21, frequency=10, scenarios=plan
    )
    (OUT / "plan.json").write_text(json.dumps(obj, indent=2))
    with (OUT / "preflight.csv").open("w") as f:
        writer = csv.DictWriter(f, checks[0].keys())
        writer.writeheader()
        writer.writerows(checks)
    print(
        "Scene checks",
        len(checks),
        "minimum start clearance",
        min(r["start_clearance_m"] for r in checks),
    )


if __name__ == "__main__":
    manifest(suite())
