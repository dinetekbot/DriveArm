"""Render measured qpos at 20 fps and the actual 10 Hz RGB inference inputs."""
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
import mujoco as mj
import teaching as t
import roads

out=Path("outputs/autonomy")
cv2.setNumThreads(1)
white=(242,246,250)
accent=(67,227,204)
gray=(164,182,202)
red=(255,132,89)

def film(path):
    meta=json.loads(path.with_suffix(".json").read_text())
    road=roads.Road.restore(meta)
    m=t.build(road)
    m.opt.disableactuator=1<<t.TEACHER
    m.vis.global_.offwidth=800
    m.vis.global_.offheight=600
    m.vis.quality.offsamples=2
    d=mj.MjData(m)
    cam=mj.MjvCamera()
    cam.distance=2.04
    cam.elevation=-27
    with np.load(path) as z:
        q=z["q"]
        raw=np.split(z["png"],z["ends"][:-1])
    dest=path.with_suffix(".mp4")
    proc=subprocess.Popen(["ffmpeg","-nostdin","-v","error","-n","-f","rawvideo","-pix_fmt","rgb24",
        "-s","1280x720","-r","20","-i","-","-an","-c:v","libx264","-threads","2","-preset","veryfast",
        "-crf","22","-pix_fmt","yuv420p","-movflags","+faststart",str(dest)],stdin=subprocess.PIPE)
    try:
        with mj.Renderer(m,height=560,width=792) as main,mj.Renderer(m,height=276,width=448) as arm:
            for i,row in enumerate(q):
                now=i/20
                d.qpos[:]=row
                mj.mj_forward(m,d)
                dtime=meta["first_exit"]
                fail=dtime and now>=dtime[0]
                final=i==len(q)-1
                status="LANE EXIT" if fail else "DRIVING"
                if final:
                    status="COMPLETE" if meta["success"] else "FAILED"
                color=red if fail or (final and not meta["success"]) else accent
                s,lateral=road.locate(row[:2])
                w,x,y,z=row[3:7]
                yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
                cam.azimuth=-60+np.degrees(yaw)
                cam.lookat[:]=[* (row[:2]+.14*np.array([np.sin(yaw),-np.cos(yaw)])),.18]
                canvas=np.full((720,1280,3),(10,21,33),np.uint8)
                def text(msg,x,y,k=.56,c=white,thick=1):
                    cv2.putText(canvas,msg,(x,y),cv2.FONT_HERSHEY_SIMPLEX,k,c,thick,cv2.LINE_AA)
                def tag(msg,x,y):
                    cv2.rectangle(canvas,(x,y),(x+205,y+29),(10,21,33),-1)
                    text(msg,x+10,y+20,.46,accent)
                main.update_scene(d,camera=cam)
                arm.update_scene(d,camera="cockpit")
                canvas[78:638,16:808]=main.render()
                canvas[78:354,816:1264]=arm.render()
                if i%2==0:
                    rgb=cv2.imdecode(raw[i//2],cv2.IMREAD_COLOR)[:,:,::-1]
                canvas[362:638,816:1264]=cv2.resize(rgb,(448,276))
                tag("SO-101   /   HANDWHEEL",816,78)
                tag("POLICY RGB   /   10 Hz",816,362)
                text("DriveArm",18,47,1.04,white,2)
                text(f"SmolVLA    /    STEP {meta['step']}",212,45,.62,accent,2)
                label="FAMILIAR" if road.split=="train" else "UNSEEN"
                text(f"{label}    {road.kind.upper()}    /    SEED {road.seed}",575,45,.62)
                text(status,1080,46,.78,color,2)
                text(f"SIM  {now:05.2f} s     {s:.2f} / 8 m     OFFSET {lateral:+.2f} m",20,674,.59)
                text(f"WHEEL  {np.degrees(d.sensor('angle').data[0]):+.1f} deg",610,674,.59,accent)
                text(f"RUN WALL TIME  {meta['wall_s']:.1f} s",945,674,.59)
                text("1x SIMULATION PLAYBACK    /    PHYSICS PAUSED DURING INFERENCE",20,704,.48,gray)
                if fail:
                    text(f"First exit   {dtime[1].upper()}   {dtime[2]}   {dtime[0]:.3f} s",836,704,.5,red)
                cv2.rectangle(canvas,(16,642),(16+int(np.clip(s/8,0,1)*1248),646),color,-1)
                proc.stdin.write(canvas.tobytes())
            for _ in range(24):
                proc.stdin.write(canvas.tobytes())
    finally:
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Video encoding failed")
    print(dest,dest.stat().st_size,flush=True)

for path in sorted(out.glob("[0-9]*-*.npz")):
    if not path.with_suffix(".mp4").exists():
        film(path)
