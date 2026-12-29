"""Read-only V2-001 diagnostics. Default uses recorded data only. --replay for workstation."""
import json, sys, math
from pathlib import Path
import numpy as np
import stress as s


def margins(road, poses):
    results = {}
    for name, tire in zip(s.NAMES, poses.transpose(1,0,2)):
        axis = tire[:,2:]
        corners = np.stack([tire[:,:2]+a*.038*axis+b*s.TIRE*axis[:,::-1]*[1,-1]
                            for a in (-1,1) for b in (-1,1)],axis=1)
        # Skip blocks only if displacement bounds prove no exit or new minimum.
        best, first = np.inf, None
        start = np.arange(0,len(tire),50)
        bound = road.width - abs(road.lateral(corners[start].reshape(-1,2))).reshape(-1,4)
        move = np.linalg.norm(corners - np.repeat(corners[start],50,axis=0)[:len(tire)],axis=2)
        lower = (bound-np.maximum.reduceat(move,start,axis=0)).min(1)
        best = bound.min()
        for i in start[lower <= max(0,best)+1e-10]:
            if first is not None and lower[i//50] > best:
                continue
            gap = road.width-abs(road.lateral(corners[i:i+50].reshape(-1,2))).reshape(-1,4).max(1)
            best = min(best,gap.min())
            if first is None and gap.min() <= 0:
                first = float((i+np.flatnonzero(gap<=0)[0])*.002)
        results[name] = dict(min_mm=float(best*1000),first_exit_s=first)
    return results


def ranges(mask):
    return [(float(a/10),float(b/10)) for a,b in np.flatnonzero(
        np.diff(np.r_[False, mask, False])).reshape(-1,2)]


def audit(path):
    r = json.loads(path.with_suffix(".quality.json").read_text())
    road = s.Course(s.Case(**json.loads(r["scenario_json"])), "train")
    with np.load(path) as z:
        d = {k:z[k] for k in z.files if k!="rgb"}
    assert road.id == str(d["layout"]) == r["layout"]
    stats = r["replay"]
    q = d["qpos"]
    delta = np.array(stats["xy_end_m"])-q[-1,:2]
    idx = abs(road.arc-15).argmin()
    angle = d["angle"]
    ratio = (angle*d["arm_q"][:,0]).sum()/(angle**2).sum()
    n = len(d["valid"])
    active_center = min(t["min_clearance_mm"] for t in r["active_lane"]["tires"].values())
    out = dict(file=path.name, original=r, teaching_corners=margins(road,d["tire_pose"]),
        missing_s=ranges(~d["valid"]),stop_s=ranges(d["stopped"]),
        peak_teaching_gap_mm=float(1000*d["gap"].max()), passive=bool(not d["force"][:,:6].any()),
        aligned=bool(np.array_equal(d["obs_index"],np.arange(n)*50) and
                     np.allclose(d["time"], np.arange(n*50+1)*.002,atol=1e-8,rtol=0)),
        active_nominal_envelope_lower_mm=active_center-math.hypot(115,38),
        peak_mm_per_m=stats["xy_peak_mm"]/stats["path_m"],
        end_left_mm=float(delta@road.left[idx]*1000),end_forward_mm=float(delta@road.forward[idx]*1000),
        fitted_gain=float(ratio),gain_fit_rms_rad=float(np.sqrt(np.mean((angle*ratio-d["arm_q"][:,0])**2))))
    if "--replay" in sys.argv:
        out["workstation"]=diagnose(d,road)
    return out


def diagnose(d,road):
    """Workstation only. Original calibration with no controller or threshold changes."""
    import collect
    import human_dataset as hd
    t=s.t
    road,m=collect.human_scene(road.case,"train")
    runs,stats=t.reproduce(m,d,max_speed=road.case.speed)
    results=dict(stages=stats,checks={})
    def check(name,fn):
        try:
            fn()
            results["checks"][name]="pass"
        except (AssertionError,ValueError,RuntimeError) as err:
            results["checks"][name]=str(err)[:300]
    check("current_gate",lambda:collect.gate(stats["corrected"]))
    check("labels",lambda:hd.labels(d,runs["corrected"],"corrected",m))
    targets=runs["corrected"]["ctrl"][::t.HOLD,:6].astype("f")
    played=t.run(m,arm=targets,speed=d["propulsion"],max_speed=road.case.speed,capture_tires=True)
    check("float32_fidelity",lambda:hd.verify_replay(played,runs["corrected"]))
    results["active_corners"]=margins(road,played["tire_pose"])
    results["played"]=t.metrics(m,d,played)
    results["active_lane"]=collect.lane_metrics(road,played)
    results["shoulder_at_clip"]=int((abs(targets[:,0])>=.11-1e-7).sum())
    def yaw(run):
        w,x,y,z=run["qpos"][:,3:7].T
        return np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
    for key,r in [("direct",runs["direct"]),("calibrated",played)]:
        err=r["angle"]-d["angle"]
        delta=r["qpos"][:,:2]-d["qpos"][:,:2]
        heading=yaw(r)-yaw(d)
        ds=np.linalg.norm(np.diff(d["qpos"][:,:2],axis=0),axis=1)
        approx=np.cumsum(ds*(np.tan(r["angle"][:-1])-np.tan(d["angle"][:-1]))/s.BASE)
        result=dict(mean_signed_rad=float(err.mean()), final_yaw_deg=float(np.degrees(heading[-1])),
                    bicycle_estimate_deg=float(np.degrees(approx[-1])), windows={})
        for steps in [50,500,2500]:
            # Relative displacement in each vehicle's own starting frame.
            def travel(run):
                xy=run["qpos"][:,:2]
                return ((xy[steps:]-xy[:-steps])@[1,1j])*np.exp(-1j*yaw(run)[:-steps])
            local=abs(travel(r)-travel(d))*1000
            result["windows"][str(steps*.002)]=dict(p95_mm=float(np.percentile(local,95)),
                                                    max_mm=float(local.max()))
        result["trace_10hz"]=dict(time=d["time"][::50].tolist(),wheel_error=err[::50].tolist(),
            heading_error=heading[::50].tolist(),xy_mm=(1000*delta[::50]).tolist(),
            state_error=(r["arm_q"]-d["arm_q"])[::50].tolist())
        results[key]=result
    return results


if __name__ == "__main__":
    files=sorted(Path("outputs/courses-v2").glob("drive-*.npz"))
    for path in files:
        if not path.stem.split("-")[-1].isdigit():
            continue
        sidecar=path.with_suffix(".quality.json")
        if not sidecar.exists() or json.loads(sidecar.read_text()).get("demo_id")!="V2-001":
            continue
        result=audit(path)
        if "--replay" in sys.argv:
            import human_dataset as hd
            with np.load(path) as data:
                try:
                    hd.check_source(data)
                    result["source"]="pass"
                except (ValueError,AssertionError) as e:
                    result["source"]=str(e)[:300]
        print(json.dumps(result,allow_nan=False),flush=True)
