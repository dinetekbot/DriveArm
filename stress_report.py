"""Summarize exact archived rechecks and any completed live stress trials separately."""

import csv
import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

out = Path("outputs/stress")


def write_csv(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summary(x):
    rec = x.get("recovery") or {}
    return dict(
        name=x.get("source") or x["config"]["name"],
        layout=x["layout"],
        center_clearance_cm=x["center"]["clearance_m"] * 100,
        footprint_clearance_cm=x["footprint"]["clearance_m"] * 100,
        footprint_compliance=x["footprint"]["compliance"],
        center_compliance=x["center"]["compliance"],
        first_tire=x["footprint"]["tire"],
        exit_s=x["footprint"]["exit_s"],
        clean_m=x["footprint"]["clean_m"],
        center_clean_m=x["center"]["clean_m"],
        distance_m=x["travel_m"],
        mae_m=x["mae_m"],
        peak_error_m=x["peak_m"],
        heading_mae_deg=x["heading_mae_deg"],
        heading_peak_deg=x["heading_peak_deg"],
        recovery_s=rec.get("time_s"),
        recovery_m=rec.get("distance_m"),
        recovered_before_exit=rec.get("before_exit"),
        rms_rad_s=x["rms_rad_s"],
        wheel_peak_rad=x["wheel_peak_rad"],
        reversals=x["reversals"],
        gap_mm=x["gap_mm"],
        limit_violations=x["joint_violations"],
        joint_margin_rad=x["joint_margin_rad"],
        peak_Nm=max(x["peak_Nm"]),
        teacher_Nm=x["teacher_Nm"],
    )


def chart(rows, title, path):
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(10, 2 + 0.50 * len(rows)), layout="constrained")
    labels = [
        r["name"].replace("5000-eval-", "").replace(".json", "").replace("-", " ").title()
        for r in rows
    ]
    for i, (tag, col) in enumerate([("center", "#a6c0cc"), ("footprint", "#076b78")]):
        v = [r[tag + "_clearance_cm"] for r in rows]
        bars = ax.barh(
            y + 0.19 * (2 * i - 1),
            v,
            height=0.34,
            color=[col if n >= 0 else "#cc5428" for n in v],
            label="Tire center" if i == 0 else "Projected tire envelope",
        )
        ax.bar_label(bars, fmt="%.1f", padding=4, fontsize=9)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.axvline(0, color="#5e7982", lw=1)
    ax.set_title(title, loc="left", pad=34, color="#15314c", fontsize=15, weight="bold")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), frameon=False, ncol=2)
    ax.set_xlabel("Minimum boundary clearance (cm)    /    Negative values indicate a departure")
    ax.margins(x=0.12)
    ax.spines[:].set_visible(False)
    fig.savefig(out / path, dpi=150)
    plt.close(fig)


def main():
    arch = out / "archived-rescore.json"
    if arch.exists():
        baseline = [summary(x) for x in json.loads(arch.read_text())]
        write_csv(out / "baseline.csv", baseline)
        chart(baseline, "DriveArm   /   Archived baseline   /   5,000 steps", "baseline.png")
    completed = []
    for name in ["screen", "expand"]:
        f = out / (name + "-manifest.json")
        if not f.exists():
            continue
        for item in json.loads(f.read_text())["scenarios"]:
            c = item["config"]
            path = out / (c["name"] + ".json")
            if not path.exists():
                print("Pending", c["name"])
                continue
            x = json.loads(path.read_text())
            assert x["config"] == c and x["layout"] == item["layout"]
            completed.append(
                dict(
                    **summary(x),
                    level=c["level"],
                    outcome=x["outcome"],
                    status=x["status"],
                    median_ms=x["median_ms"],
                    p95_ms=x["p95_ms"],
                    sim_s=x["sim_s"],
                    wall_s=x["wall_s"],
                    warnings=x["warnings"]
                )
            )
    if completed:
        write_csv(out / "results.csv", completed)
        chart(completed, "DriveArm   /   Closed-loop stress trials   /   5,000 steps", "stress.png")
        failures = [r["name"] for r in completed if r["outcome"] != "completed"]
        names = [r["name"] for r in completed if r["outcome"] == "completed"]
        selected = []
        for group in [
            ("long50", "long30", "long15"),
            ("sharp", "slalom", "bends", "late"),
            ("drift-right", "yaw-plus15", "offset-minus30"),
            ("dusk", "hedge", "yellow"),
            ("combined",),
        ]:
            choice = next((n for n in group if n in names), None)
            if choice:
                selected.append(choice)
        selected = list(dict.fromkeys(selected + failures[:3]))
        (out / "selection.json").write_text(json.dumps(selected))
        print(len(completed), "trials", len(failures), "failures", failures)


if __name__ == "__main__":
    main()
