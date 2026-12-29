"""Re-score archived final-policy drives, without representing them as new policy runs."""

import json
from pathlib import Path
import numpy as np
from stress import Case, scene, OUT, t, NAMES, mj
from stress_run import metrics


def repeat(path):
    old = json.loads(path.read_text())
    c = Case(path.stem, 0, old["kind"], old["seed"])
    road, m, d = scene(c)
    assert road.id == old["layout"]
    time_s = np.arange(1, 1 + len(old["trace"]) * t.HOLD) * t.DT
    target = np.array(old["trace"])[:, 4:]
    run = t.run(m, arm=target, speed=np.minimum(0.55, 0.9 * time_s), data=d)
    q = run["qpos"]
    np.testing.assert_allclose(
        run["angle"][t.HOLD :: t.HOLD], np.array(old["trace"])[:, 3], atol=1e-7
    )
    axles = np.empty((len(q), 4, 4))
    tires = [d.geom("rubber_" + k) for k in NAMES]
    for i, state in enumerate(q):
        d.qpos[:] = state
        mj.mj_kinematics(m, d)
        mj.mj_fwdPosition(m, d)
        for j, g in enumerate(tires):
            axles[i, j, :2] = g.xpos[:2]
            axles[i, j, 2:] = g.xmat.reshape(3, 3)[:2, 2]
    r = metrics(road, m, q, run["angle"], axles, run["force"], run["gap"])
    assert abs(r["mae_m"] - old["center_mae_m"]) < 1e-5
    assert abs(r["center"]["compliance"] - old["compliant_fraction"]) < 1e-5
    return dict(layout=road.id, source=path.name, **r)


if __name__ == "__main__":
    paths = sorted(Path("outputs/autonomy").glob("5000-eval-*.json"))
    assert len(paths) == 8
    OUT.mkdir(parents=True, exist_ok=True)
    result = [repeat(p) for p in paths]
    (OUT / "archived-rescore.json").write_text(json.dumps(result, indent=2))
    print(
        [(r["source"], r["center"]["clearance_m"], r["footprint"]["clearance_m"]) for r in result]
    )
