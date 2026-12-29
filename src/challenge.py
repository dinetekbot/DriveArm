"""Preview a circuit or explicitly evaluate frozen V2-7500 with paused physics."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import os
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path
import time

import cv2
import mujoco as mj
import numpy as np

import drive
import stress
import teaching as t
from circuits import Circuit, check
from cw_source import SHA


class OpenRoute(stress.Course):
    open_route = True

    def __init__(self, path):
        raw = path.read_bytes()
        self.digest = hashlib.sha256(raw).hexdigest()
        self.config = c = json.loads(raw)
        super().__init__(stress.Case(**c["case"]), c["split"])
        if "layout" in c:
            check(self.id == c["layout"], "Training layout mismatch")
        self.length, self.speed = self.finish, self.case.speed
        self.radius = 1/self.curvature
        self.origin = (self.divider.min(0)+self.divider.max(0))/2
        self.span = (np.ptp(self.divider,axis=0).max()+4*self.width)*1.04
        c.update(offset_m=self.case.offset, heading_deg=self.case.heading)

    def draw(self, world):
        from xml.etree.ElementTree import SubElement
        from steering import xyz
        super().draw(world)
        SubElement(world, "camera", name="overhead", pos=xyz([*self.origin,self.span/2]), fovy="90")


def route(path):
    if path.stem in ("left", "right", "v2-easy", "v2-normal"):
        return OpenRoute(path)
    return Circuit(path,wide=path.stem=="v2-hard")


def scene(r):
    m = t.build(r)
    m.vis.quality.offsamples = 0
    d = mj.MjData(m)
    d.qpos[0] = r.config["offset_m"]
    a = math.radians(r.config["heading_deg"])/2
    d.qpos[3:7] = [math.cos(a), 0, 0, math.sin(a)]
    mj.mj_forward(m, d)
    check(not d.ncon and min(stress.clearance(r,m,d)[1]) > 0, "Invalid spawn")
    return m,d


def text(img, value, pos, size=.55, color=(245,248,250)):
    cv2.putText(img,value,pos,cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)


def overhead(renderer,d,r,path):
    renderer.update_scene(d,camera="overhead")
    renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
    img = renderer.render()
    # Camera looks down world -Z. Draw only on the spectator copy.
    def pixel(xy):
        return np.rint(320+(np.array(xy)-r.origin)*[640,-640]/r.span).astype(np.int32)
    if len(path)>1:
        cv2.polylines(img,[pixel(path)],False,(0,238,255),2,cv2.LINE_AA)
    p = pixel([0,0])
    cv2.arrowedLine(img,tuple(p),tuple(p+[0,22]),(255,192,35),3,tipLength=.45)
    if path:
        cv2.circle(img,tuple(pixel(path[-1])),4,(0,238,255),-1)
    img = cv2.copyMakeBorder(img,56,42,0,0,cv2.BORDER_CONSTANT,value=(13,24,37))
    text(img,r.config["name"],(18,37),.88)
    text(img,r.config["difficulty"].upper(),(422,35),.53,(60,225,199))
    kind = "OPEN" if getattr(r,"open_route",False) else "1 LAP"
    text(img,f'{r.length:.1f} m   /   R min {r.radius:.2f} m   /   {r.speed:.2f} m/s set   /   {kind}',(18,723))
    return img


class Lap:
    """Accumulate signed progress through adjacent samples, including the seam."""
    def __init__(self,r):
        self.r = r
        self.s = 0.
        self.index = int(np.searchsorted(r.arc,0))
        self.samples = self.inside = self.error = self.peak = 0
        self.exit = None

    def update(self,q,tires,step):
        r = self.r
        axis = tires[:,:,2:]
        corner = np.stack([tires[:,:,:2]+s*.038*axis+e*t.vehicle.TIRE*axis[:,:,[1,0]]*[1,-1]
                           for s in (-1,1) for e in (-1,1)],2)
        # Local polyline projection for all 16 footprint corners at every 2 ms.
        ix = self.index+np.arange(-22,23)
        opened = getattr(r,"open_route",False)
        if opened:
            ix = ix[(ix>=0)&(ix<len(r.arc)-1)]
        else:
            ix %= len(r.arc)-1
        edge = r.center[ix+1]-r.center[ix]
        points = np.concatenate((q[:,None,:2],corner.reshape(len(q),16,2)),axis=1)
        delta = points[:,:,None,:]-r.center[ix]
        u = np.clip(np.einsum("ijkl,kl->ijk",delta,edge)/(edge**2).sum(1),0,1)
        residual = delta-u[...,None]*edge
        dist = np.sqrt(np.einsum("ijkl,ijkl->ijk",residual,residual))
        near = dist.min(2)
        inside = near[:,1:].max(1) <= r.width
        if self.exit is None and not inside.all():
            self.exit = float((step+np.flatnonzero(~inside)[0])*t.DT)
        self.inside += int(inside.sum())
        self.samples += len(q)
        self.error += near[:,0].sum()
        self.peak = max(self.peak,near[:,0].max())
        j = dist[-1,0].argmin()
        check(0 < j < len(ix)-1, "Lost local track projection")
        self.index = ix[j]
        s = r.arc[self.index]+u[-1,0,j]*np.diff(r.arc)[self.index]
        change = s-self.s if opened else (s-self.s+r.length/2)%r.length-r.length/2
        check(abs(change)<.3, "Discontinuous lap progress")
        self.s += change


def display(top,cockpit,d,r,lap,trace,rgb,label):
    cockpit.update_scene(d,camera="cockpit")
    panel = np.full((738,320,3),[13,24,37],np.uint8)
    panel[:cockpit.height] = cockpit.render()
    panel[330:530] = rgb
    text(panel,"ROAD  /  POLICY RGB",(12,323))
    text(panel,"SO-101",(10,24))
    text(panel,f"{label}    SIM {d.time:.1f} s",(14,565))
    progress = "Route" if getattr(r,"open_route",False) else "Lap"
    text(panel,f"{progress} {100*lap.s/r.length:.1f}%    {np.linalg.norm(d.qvel[:2]):.2f} m/s",(14,603))
    text(panel,f"Lane {100*lap.inside/lap.samples if lap.samples else 100:.2f}%",(14,641))
    text(panel,"LANE EXIT" if lap.exit is not None else "IN LANE",(14,677))
    text(panel,"Static preview" if label=="PREVIEW" else "10 Hz simulated control",(14,717))
    trace.append(d.qpos[:2].copy())
    return cv2.cvtColor(np.hstack([overhead(top,d,r,trace),panel]),cv2.COLOR_RGB2BGR)


class LiveView:
    """Publish complete JPEGs atomically so the GUI never blocks physics."""

    def __init__(self, stack, python, title):
        self.folder = Path(stack.enter_context(TemporaryDirectory()))
        self.worker = subprocess.Popen([python, str(Path(__file__).with_name("live_view.py")), self.folder, title, str(os.getpid())])
        stack.callback(self.close)

    def closed(self):
        code = self.worker.poll()
        if code is not None and code != 0:
            raise RuntimeError("Desktop viewer failed. Check the display or set DRIVEARM_HEADLESS=1.")
        return code is not None

    def show(self, frame):
        path = self.folder / "next.jpg"
        check(cv2.imwrite(str(path), frame), "Cannot write spectator frame")
        path.replace(self.folder / "view.jpg")

    def close(self):
        (self.folder / "done").touch()
        try:
            self.worker.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.worker.terminate()
            self.worker.wait()


def evaluate(r,m,d,top,stack,folder,out,device,smoke=False,viewer=None,clip_seconds=None,guarded=False,telemetry=False):
    def camera(h,w):
        return stack.enter_context(mj.Renderer(m,height=h,width=w,max_geom=m.ngeom+100))
    road = camera(200,320)
    cockpit = camera(r.config["cockpit_px"],320)
    if viewer:
        initial = drive.observation(road,d)
        viewer.show(display(top,cockpit,d,r,Lap(r),[],initial,"PREVIEW"))
        if viewer.closed():
            return
    guard = None
    if (guarded or clip_seconds) and device == "cpu":
        from cw_recover import Guard
        guard = Guard()
    import torch
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    from drivearm_policy import load,predict
    manifest = json.loads(Path("docs/v2-verified-007500.json").read_text())["sha256"]
    for file, expected in manifest.items():
        if file.startswith("pretrained_model/") and file.endswith(".safetensors") and not file.endswith("/model.safetensors"):
            check(hashlib.sha256((folder/Path(file).name).read_bytes()).hexdigest()==expected,"Wrong normalization")
    with (folder/"model.safetensors").open("rb") as f:
        check(hashlib.file_digest(f,"sha256").hexdigest()==SHA,"Wrong V2 weights")
    print(f"Loading V2-7500 on {device}...", flush=True)
    if viewer and viewer.closed():
        return
    policy = load(folder,device)
    if telemetry:
        from cw_live import observe
        publish = stack.enter_context(observe(r.config["name"], bool(viewer)))
    torch.manual_seed(21)  # Same per-drive seed as stress_run.evaluate.
    if viewer:
        (viewer.folder / "live").write_text(device.upper())
    writer = cv2.VideoWriter(str(out/"lap.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),10,(960,738))
    stack.callback(writer.release)
    check(writer.isOpened(),"No MP4 encoder")
    actions = stack.enter_context((out/"actions.jsonl").open("x"))
    lap = Lap(r)
    trace = []
    ids = np.flatnonzero(m.jnt_limited)
    gap = torque = peak = 0.
    limits = 0
    status = "timeout"
    start = time.monotonic()
    for tick in range(int(r.config["timeout_s"]*10)):
        if clip_seconds and tick >= 10 * clip_seconds:
            status = "clip-end"
            break
        if guard:
            try:
                guard.tick()
            except ValueError as error:
                print(error, flush=True)
                status = "resource-stop"
                break
        if viewer and viewer.closed():
            status = "user-stop"
            break
        rgb = drive.observation(road,d)
        frame = display(top,cockpit,d,r,lap,trace,rgb,"V2-7500")
        if viewer:
            viewer.show(frame)
        state = torch.tensor(d.qpos[7:13],dtype=torch.float32)
        action = predict(policy,torch.from_numpy(rgb.copy()).permute(2,0,1).float()/255,state)[0]
        if viewer and viewer.closed():
            status = "user-stop"
            break
        if not np.all((action>=m.actuator_ctrlrange[:6,0]) & (action<=m.actuator_ctrlrange[:6,1])):
            status = "target-limit"
            break
        # All views captured at the same pre-command instant.
        if telemetry:
            publish(rgb, d)
        writer.write(frame)
        i = tick*t.HOLD
        part = t.run(m,arm=action[None,:],data=d,capture_tires=True,max_speed=.75,
                     speed=np.minimum(r.speed,.9*t.DT*(i+np.arange(1,51))))
        print(json.dumps(dict(tick=tick, sim_s=tick/10, positions_rad=state.tolist(),
                              targets_rad=action.tolist()), allow_nan=False), file=actions, flush=True)
        first = int(tick>0)
        q = part["qpos"][first:]
        lap.update(q,part["tire_pose"][first:],i+first)
        if tick % 25 == 0:
            print(f"{d.time:.1f} s simulated | {lap.s:.2f}/{r.length:.2f} m | "
                  f"{100*lap.inside/lap.samples:.2f}% in lane", flush=True)
        joint = q[:,m.jnt_qposadr[ids]]
        limits += int(((joint<m.jnt_range[ids,0]) | (joint>m.jnt_range[ids,1])).sum())
        gap = max(gap,float(part["gap"].max()))
        torque = max(torque,float(abs(part["force"][:,-1]).max()))
        peak = max(peak,float(abs(part["force"][:,:6]).max()))
        if sum(d.warning.number) or gap>=.001 or abs(part["angle"]).max()>.7 or limits or torque:
            status = "physics-stop"
            break
        if lap.peak > r.width+.45:
            status = "off-road"
            break
        if lap.s >= r.length:
            status = "finish"
            break
        if smoke:
            if device == "cuda":
                torch.cuda.synchronize()
                print(f"PyTorch peak allocated {torch.cuda.max_memory_allocated()/2**20:.1f} MiB, "
                      f"peak reserved {torch.cuda.max_memory_reserved()/2**20:.1f} MiB (load + one step)")
            print(f"Live {device.upper()} check passed. One action applied for 0.1 simulated seconds. No lap evaluated.")
            return
    check(not smoke, f"Setup check failed: {status}")
    report = dict(status=status,completed=status=="finish",clean=status=="finish" and lap.exit is None,
                  sim_s=d.time,wall_s=time.monotonic()-start,progress_m=lap.s,lap_m=r.length,
                  compliance=lap.inside/lap.samples if lap.samples else None,exit_s=lap.exit,
                  mean_error_m=lap.error/lap.samples if lap.samples else None,max_error_m=lap.peak,
                  gap_mm=gap*1000,teacher_Nm=torque,arm_peak_Nm=peak,joint_violations=limits,
                  config_sha256=r.digest,weights_sha256=SHA,device=device)
    report.update(seed=21, circuit=r.config["name"], lane_width_m=2*r.width,
                  route_type="open" if getattr(r,"open_route",False) else "closed")
    if clip_seconds:
        report["requested_clip_seconds"] = clip_seconds
    (out/"result.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report)
    if (out/"lap.mp4").is_file():
        print("Video preview:", (out/"lap.mp4").resolve())
        print("Driving report:", (out/"result.json").resolve())


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config",type=Path)
    p.add_argument("--views",type=Path)
    p.add_argument("--preview",type=Path)
    p.add_argument("--evaluate",type=Path,metavar="POLICY")
    p.add_argument("--out",type=Path)
    p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    p.add_argument("--smoke",action="store_true",help="Check one live prediction in a temporary directory")
    p.add_argument("--viewer-python",type=Path,help="Python interpreter with desktop OpenCV")
    p.add_argument("--telemetry",action="store_true",help="Use the configured Cyberwave observer")
    p.add_argument("--guarded",action="store_true",help="Monitor CPU resources between predictions")
    p.add_argument("--clip-seconds",type=int,help="Stop a fresh recording after this many simulated seconds")
    args = p.parse_args()
    if args.telemetry:
        from cw_config import telemetry_enabled
        if not args.evaluate or args.smoke or not telemetry_enabled():
            p.error("Telemetry requires live evaluation and DRIVEARM_TELEMETRY=true")
    if args.clip_seconds is not None and (args.clip_seconds < 1 or not args.evaluate or args.smoke):
        p.error("--clip-seconds requires a positive duration and --evaluate without --smoke")
    if args.smoke and (not args.evaluate or args.out):
        p.error("--smoke requires --evaluate without --out")
    if args.evaluate:
        import logging
        from deployment import select_device, WarningFormatter
        handler = logging.StreamHandler()
        handler.setFormatter(WarningFormatter(logging.BASIC_FORMAT))
        logging.basicConfig(handlers=[handler])
        import torch
        args.device = select_device(torch, args.device)
        print(f"Live inference device: {args.device}", flush=True)
    cv2.setNumThreads(1)
    r = route(args.config)
    print(r.config["name"],r.length,r.radius,r.digest)
    if args.preview or args.views or args.evaluate:
        with ExitStack() as stack:
            viewer = LiveView(stack,args.viewer_python,r.config["name"]) if args.viewer_python else None
            m,d = scene(r)
            top = stack.enter_context(mj.Renderer(m,height=640,width=640,max_geom=m.ngeom+100))
            if args.preview:
                check(cv2.imwrite(str(args.preview),overhead(top,d,r,[])[:,:,::-1]),"Preview write failed")
            if args.views:
                with mj.Renderer(m,height=200,width=320,max_geom=m.ngeom+100) as road:
                    rgb = drive.observation(road,d)
                with mj.Renderer(m,height=r.config["cockpit_px"],width=320,max_geom=m.ngeom+100) as cockpit:
                    check(cv2.imwrite(str(args.views),display(top,cockpit,d,r,Lap(r),[],rgb,"PREVIEW")),"Write failed")
            if args.evaluate:
                if args.smoke:
                    args.out = Path(stack.enter_context(TemporaryDirectory())) / "check"
                check(args.out is not None,"Specify a fresh --out directory")
                check(args.config.with_suffix(".sha256").read_text().strip()==r.digest,"Unfrozen configuration")
                args.out.mkdir(parents=True)
                evaluate(r,m,d,top,stack,args.evaluate,args.out,args.device,args.smoke,viewer,args.clip_seconds,args.guarded,args.telemetry)
