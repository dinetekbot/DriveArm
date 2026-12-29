"""Closed-loop DriveArm trials. Road identity and poses are scoring inputs only."""
import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter

import cv2
import mujoco as mj
import numpy as np
import torch

import collect
import drive
import roads
import teaching as t
from drivearm_policy import load, predict

OUT = Path("outputs/autonomy")
SEED = 21


def score(m, road, runs):
    def flatten(key):
        return np.concatenate([runs[0][key][:1]] + [r[key][1:] for r in runs])
    q, angle, gap = map(flatten, ("qpos", "angle", "gap"))
    force = np.concatenate([r["force"] for r in runs])
    metrics = collect.lane_metrics(road, {"qpos":q})
    tire = metrics["tires"]
    events = sorted((v["first_s"],k,v["boundary"]) for k,v in tire.items() if "first_s" in v)
    xy = q[:,:2]
    length = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
    i = int(round(events[0][0]/t.DT)) if events else len(q)-1
    w,x,y,z=q[:,3:7].T
    a=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
    left=np.stack((np.cos(a),np.sin(a)),1)
    front=np.stack((np.sin(a),-np.cos(a)),1)
    valid=np.ones(len(q),bool)
    for side,end in t.vehicle.CORNERS.values():
        points=xy+side*t.vehicle.TRACK/2*left-end*t.vehicle.BASE/2*front
        valid &= abs(road.lateral(points)) < road.width
    ids=np.flatnonzero(m.jnt_limited)
    margin=np.minimum(q[:,m.jnt_qposadr[ids]]-m.jnt_range[ids,0],
                      m.jnt_range[ids,1]-q[:,m.jnt_qposadr[ids]])
    delta=np.diff(angle[::t.HOLD])
    signs=np.sign(delta[abs(delta)>0.003])
    metrics.update(first_exit=events[0] if events else None, distance_m=float(length[-1]),
                   distance_before_exit_m=float(length[i]), clean_progress_m=float(np.clip(road.locate(xy[i])[0],0,8)),
                   compliant_fraction=float(valid.mean()), wheel_range_rad=[float(angle.min()),float(angle.max())],
                   wheel_rate_rms=float(np.sqrt(np.mean((np.diff(angle)/t.DT)**2))),
                   wheel_variation_rad=float(abs(np.diff(angle)).sum()), reversals=int((np.diff(signs)!=0).sum()),
                   gap_mm=float(1000*gap.max()),peak_torque_Nm=float(abs(force[:,:6]).max()),
                   joint_torque_Nm=abs(force[:,:6]).max(axis=0).tolist(),teacher_Nm=float(abs(force[:,-1]).max()),
                   joint_margin_rad=float(margin.min()),limit_violations=int((margin<0).sum()))
    return metrics


def trial(step,bundle,road,film):
    name=f"{step}-{road.split}-{road.kind}-{road.seed}"
    output=OUT/(name+".json")
    if output.exists():
        return
    used=int(subprocess.check_output(["du","-sB1","."]).split()[0])
    if used>39*2**30:
        raise RuntimeError("Storage reserve reached")
    torch.manual_seed(SEED)
    m=t.build(road)
    m.opt.disableactuator=1<<t.TEACHER
    m.vis.quality.offsamples=0
    d=mj.MjData(m)
    mj.mj_forward(m,d)
    runs,latency,images,trace=[],[],[],[]
    status="timeout"
    start=perf_counter()
    with mj.Renderer(m,height=200,width=320) as r:
        for tick in range(160):
            rgb=drive.observation(r,d)
            if film:
                images.append(cv2.imencode(".png",rgb[:,:,::-1])[1])
            image=torch.from_numpy(rgb.copy()).permute(2,0,1).float()/255
            pose=torch.tensor(d.qpos[7:13],dtype=torch.float32)
            before=d.time
            torch.cuda.synchronize()
            now=perf_counter()
            target=predict(bundle,image,pose)[0]
            torch.cuda.synchronize()
            latency.append(1000*(perf_counter()-now))
            assert d.time==before and m.opt.disableactuator==1<<t.TEACHER
            speed=np.minimum(.55,.9*t.DT*(tick*t.HOLD+np.arange(1,t.HOLD+1)))
            if not np.all((m.actuator_ctrlrange[:6,0]<=target)&(target<=m.actuator_ctrlrange[:6,1])):
                status="target limit"
                break
            part=t.run(m,arm=target[None,:],speed=speed,data=d)
            runs.append(part)
            progress,error=road.locate(d.qpos[:2])
            trace.append([float(d.time),float(progress),float(error),float(part["angle"][-1]),*target.tolist()])
            if part["gap"].max()>=.001 or abs(part["angle"]).max()>.7 or any(d.warning.number):
                status="physics stop"
                break
            if progress>=roads.FINISH:
                status="finish"
                break
        if film and len(images)==len(runs):
            images.append(cv2.imencode(".png",drive.observation(r,d)[:,:,::-1])[1])
    elapsed=perf_counter()-start
    metrics=score(m,road,runs) if runs else {}
    success=status=="finish" and not metrics.get("first_exit") and not metrics.get("limit_violations")
    result=dict(**road.metadata(),step=step,width_m=2*road.width,seed_torch=SEED,status=status,
                success=success,sim_s=float(d.time),wall_s=elapsed,warning_count=int(sum(d.warning.number)),
                median_ms=float(np.median(latency)),p95_ms=float(np.percentile(latency,95)),
                misses=sum(int(x>100) for x in latency),latency_ms=latency,trace=trace,**metrics)
    if film and runs and (step == 5000 or (not success and not list(OUT.glob(f"{step}-*.npz")))):
        q=np.concatenate([r["qpos"][:-1:25] for r in runs]+[runs[-1]["qpos"][-1:]])
        np.savez(OUT/(name+".npz"),q=q,png=np.concatenate(images),ends=np.cumsum([len(i) for i in images]))
    output.write_text(json.dumps(result,allow_nan=False))
    print(name,status,success,metrics.get("first_exit"),elapsed,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=["first","final","compare"])
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    known=json.loads(Path("train_layouts.json").read_text())
    assert len(known)==7 and sum(known.values())==24
    cases=[roads.Road(k,"train",0) for k in roads.KINDS]+[roads.Road(k,"eval",s) for s in (0,1) for k in roads.KINDS]
    assert len({r.id for r in cases})==len(cases)
    assert all((r.id in known)==(r.split=="train") for r in cases)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32=False
    for step in ([500,1500,2500] if args.phase=="compare" else [5000]):
        folder=Path("outputs/drivearm-run/checkpoints")/f"{step:06d}"/"pretrained_model"
        bundle=load(folder,"cuda",Path("outputs/smolvlm-fp32"))
        assert all(p.dtype==torch.float32 for p in bundle[0].parameters())
        for road in (cases[:1] if args.phase=="first" else cases):
            trial(step,bundle,road,True)
        del bundle
        torch.cuda.empty_cache()
