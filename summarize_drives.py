"""Validate and aggregate closed-loop traces. Only reads historical run files."""
import csv
import json
from pathlib import Path
import numpy as np
import roads

out = Path("outputs/autonomy")
known = json.loads(Path("outputs/lerobot/right-v2-01/manifest.json").read_text())["groups"]
assert {k:len(v["episodes"]) for k,v in known.items()}==json.loads((out/"train_layouts.json").read_text())
rows = [json.loads(p.read_text()) for p in sorted(out.glob("[0-9]*-*.json"))]
assert rows
for r in rows:
    road=roads.Road.restore(r)
    assert (r["layout"] in known)==(r["split"]=="train")
    assert r["teacher_Nm"] == 0 and r["seed_torch"]==21
    assert np.isfinite(r["trace"]).all() and np.isfinite(r["latency_ms"]).all()
    np.testing.assert_allclose(np.array(r["trace"])[:,0], .1*np.arange(1,len(r["trace"])+1), atol=1e-9)
    assert (r["first_exit"] is None) == (r["compliant_fraction"] == 1)
    assert r["success"] == (r["status"]=="finish" and r["first_exit"] is None and r["limit_violations"]==0)
    r["reversals_s"]=r["reversals"]/r["sim_s"]
    r["tick_count"]=len(r["latency_ms"])
    r["turn_deg"]=float(np.degrees(road.yaw[-1]))
    r["yaw_span_deg"]=float(np.degrees(np.ptp(road.yaw)))
    r["exit_s"],r["tire"],r["edge"]=r["first_exit"] or (None,None,None)
    r["wheel_min_rad"],r["wheel_max_rad"]=r["wheel_range_rad"]

def write(name,data):
    fields=[k for k in data[0] if k not in ("tires","trace","latency_ms","joint_torque_Nm","wheel_range_rad","first_exit")]
    with (out/name).open("w") as f:
        writer=csv.DictWriter(f,fields,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(data)

write("trials.csv",rows)
summary=[]
for step in (500,1500,2500,5000):
    for split in roads.SPLITS:
        rr=[r for r in rows if r["step"]==step and r["split"]==split]
        if not rr: continue
        if len(rows)==48:
            assert {r["layout"] for r in rr}=={r["layout"] for r in rows if r["step"]==5000 and r["split"]==split}
            assert len(rr)==(4 if split=="train" else 8)
        def values(k):return np.array([r[k] for r in rr])
        lat=np.concatenate([r["latency_ms"] for r in rr])
        stats=dict(step=step,split=split,n=len(rr),success=sum(r["success"] for r in rr),
                   finished=sum(r["status"]=="finish" for r in rr),
                   mean_clean_progress_m=values("clean_progress_m").mean(),
                   mean_distance_before_exit_m=values("distance_before_exit_m").mean(),
                   compliance_pct=100*values("compliant_fraction").mean(),
                   mean_abs_error_m=values("center_mae_m").mean(),peak_error_m=values("center_peak_m").max(),
                   rms_rate_mean_rad_s=values("wheel_rate_rms").mean(),mean_reversals_s=values("reversals_s").mean(),
                   max_gap_mm=values("gap_mm").max(),peak_torque_Nm=values("peak_torque_Nm").max(),
                   min_margin_rad=values("joint_margin_rad").min(),limit_violations=values("limit_violations").sum(),
                   warnings=values("warning_count").sum(),median_ms=np.median(lat),p95_ms=np.percentile(lat,95),
                   over_100ms_pct=100*np.mean(lat>100),sim_s=values("sim_s").sum(),wall_s=values("wall_s").sum())
        summary.append(stats)
        print(step, split, len(rr),stats["success"],"avg clean m", round(stats["mean_clean_progress_m"],3),
              "mean abs m",round(stats["mean_abs_error_m"],3))
write("summary.csv",summary)
if len(rows)==48:
    assert len(summary)==8
    for k in ("warning_count","limit_violations","teacher_Nm","gap_mm","peak_torque_Nm","reversals","wheel_rate_rms"):
        print(k,max(r[k] for r in rows))
    print("min joint margin",min(r["joint_margin_rad"] for r in rows))
