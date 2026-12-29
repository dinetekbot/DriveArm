"""Re-render the two closed suites from their logged actions, without inference."""
from pathlib import Path
import os, sys, json, time, subprocess
import numpy as np
import cv2
from stress import scene, Case, mj, t, camera
from drive import observation
from v2_score import results, read

ROOT = Path('outputs').resolve()
OUT = ROOT/'film7500'
SHA = read(ROOT/'v2-selection.json')['sha256']
CASES = results(ROOT,'dev-7500')+results(ROOT,'final-7500')
assert len(CASES)==62 and all(r['v2_sha256']==SHA for r in CASES)
cv2.setNumThreads(1)
os.chdir(OUT)
SENSOR = next((p for p in Path('/sys/class/hwmon').glob('*/temp1_label') if p.read_text().strip()=='Package id 0'),None)
COUNT = Path('/sys/devices/system/cpu/cpu0/thermal_throttle/package_throttle_count')
LOCAL = os.getenv('FILM_FEDORA')
base = int(COUNT.read_text()) if LOCAL else None
peak=0

def safe():
    global peak
    if not LOCAL:
        return
    while True:
        temp = int(SENSOR.with_name('temp1_input').read_text())/1000
        peak=max(temp,peak)
        if temp>=85 or int(COUNT.read_text())>base:
            raise RuntimeError(f'Thermal stop at {temp} C')
        if temp<74:
            return
        time.sleep(2)

def simulate(r, render=None):
    c=Case(**r['config'])
    road,m,d=scene(c)
    assert road.id==r['layout'] and m.opt.disableactuator==1<<t.TEACHER
    trace=np.array(r['trace'])
    errors=np.zeros(4)
    if render:
        render.open(m,d,road)
    for i,row in enumerate(trace):
        if LOCAL:
            time.sleep(.14 if i%20 else 2)
        safe()
        if render:
            render.frame(i)
        for j in range(t.HOLD):
            d.ctrl[:6]=row[4:]
            t.vehicle.drive(d,d.ctrl[0],min(c.speed,.9*t.DT*(i*t.HOLD+j+1)))
            mj.mj_step(m,d)
            mj.mj_forward(m,d)
            assert not d.actuator_force[-1]
        values=[d.time,*road.locate(d.qpos[:2]),d.sensor('angle').data[0]]
        errors=np.maximum(errors,np.abs(values-row[:4]))
    if render:
        render.frame(len(trace))
        render.close()
    print(c.name,len(trace),errors,peak,flush=True)
    assert np.all(errors<1e-5),errors
    return errors.tolist()

if __name__=='__main__' and sys.argv[1]=='test':
    simulate(CASES[0])

WHITE=(240,246,251)
MINT=(82,232,195)
GREY=(172,193,215)
RED=(255,126,93)
BG=(9,18,31)
FPS=20

def label(img,x,y,text,size=.55,color=WHITE,bold=1):
    cv2.putText(img,text,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,bold,cv2.LINE_AA)

def describe(c):
    parts=[c.kind.upper(),f'{c.length} m',f'{c.speed:.2f} m/s']
    if c.offset: parts.append(f'{c.offset*100:+.0f} cm')
    if c.heading: parts.append(f'{c.heading:+.0f} deg')
    for k in ('mass','steering','wheelbase','friction'):
        if getattr(c,k)!=1: parts.append(f'{k} {getattr(c,k):.1f}x')
    return '   /   '.join(parts)

class Clip:
    def __init__(self,idx,preview=False):
        self.idx=idx
        self.r=CASES[idx]
        self.c=Case(**self.r['config'])
        self.preview=preview

    def open(self,m,d,road):
        self.d,self.road=d,road
        m.vis.global_.offwidth=800
        m.vis.global_.offheight=560
        self.cam=mj.MjvCamera()
        self.cam.distance=2.06
        self.cam.elevation=-29
        self.main=mj.Renderer(m,height=560,width=800,max_geom=10000)
        self.arm=mj.Renderer(m,height=274,width=440,max_geom=10000)
        self.view=mj.Renderer(m,height=200,width=320,max_geom=10000)
        if not self.preview:
            self.proc=subprocess.Popen(['ffmpeg','-v','error','-nostdin','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720','-r','20','-i','-','-an','-c:v','libx264','-threads','1','-preset','ultrafast','-crf','21','-pix_fmt','yuv420p','-x264-params','asm=auto',f'{self.idx:02d}.partial.mp4'],stdin=subprocess.PIPE)

    def frame(self,i):
        if self.preview and i!=4:
            return
        d,c,r=self.d,self.c,self.r
        s,lat=self.road.locate(d.qpos[:2])
        w,x,y,z=d.qpos[3:7]
        yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
        self.cam.azimuth=-61+np.degrees(yaw)
        self.cam.lookat[:]=[*(d.qpos[:2]+.16*np.array([np.sin(yaw),-np.cos(yaw)])),.18]
        canvas=np.full((720,1280,3),BG,np.uint8)
        self.main.update_scene(d,camera=self.cam)
        self.arm.update_scene(d,camera='cockpit')
        canvas[74:634,16:816]=self.main.render()
        canvas[74:348,824:1264]=self.arm.render()
        canvas[359:634,824:1264]=cv2.resize(camera(observation(self.view,d),c),(440,275))
        for title,y0,width in [('SO-101   /   HANDWHEEL',74,214),('ROAD CAMERA   /   REPLAY',359,233)]:
            cv2.rectangle(canvas,(824,y0),(824+width,y0+26),BG,-1)
            label(canvas,834,y0+18,title,.46,MINT)
        name=c.name.replace('-',' ').upper()
        label(canvas,17,36,'DriveArm',.91,WHITE,2)
        label(canvas,18,58,'SmolVLA   /   V2   /   7,500 steps',.45,MINT)
        label(canvas,312,34,name,.78,WHITE,2)
        info=describe(c)
        label(canvas,313,58,info,min(.48,630/(cv2.getTextSize(info,0,1,1)[0][0])),GREY)
        group='DEVELOPMENT' if self.idx<46 else 'HELD OUT'
        label(canvas,998,29,group,.51,GREY)
        label(canvas,1173,31,f'{self.idx+1:02d} / 62',.61,WHITE,2)
        exit_s=r['footprint']['exit_s']
        end=i==len(r['trace'])
        failed=exit_s is not None and i/10>=exit_s
        color=RED if failed else MINT
        result='LANE EXIT' if failed else ('CLEAN FINISH' if end else 'IN LANE')
        if failed:
            result+=f"   {r['footprint']['tire'].upper()}  {exit_s:.3f} s"
        label(canvas,998,58,result,.55,color,2)
        canvas[639:643,16:1264]=(37,58,79)
        canvas[639:643,16:16+int(np.clip(s/c.length,0,1)*1248)]=color
        label(canvas,18,675,f'SIM   {i/10:05.1f} s',.62)
        label(canvas,248,675,f'ROAD   {s:.2f} / {c.length} m',.62)
        label(canvas,566,675,f'OFFSET   {lat:+.2f} m',.62)
        label(canvas,848,675,f"WHEEL   {np.degrees(d.sensor('angle').data[0]):+.1f} deg",.62,color)
        label(canvas,18,704,'2x SIM TIME    /    RECORDED MOTOR TARGETS    /    10 Hz CONTROL    /    PAUSED INFERENCE',.49,GREY)
        label(canvas,1001,704,f"ORIGINAL RUN   {r['wall_s']:.1f} s",.5,GREY)
        if self.preview:
            cv2.imwrite('preview.jpg',canvas[:,:,::-1])
            return
        data=canvas.tobytes()
        for _ in range(17 if end else 1):
            self.proc.stdin.write(data)

    def close(self):
        for renderer in (self.main,self.arm,self.view):
            renderer.close()
        if not self.preview:
            self.proc.stdin.close()
            if self.proc.wait():
                raise RuntimeError('encoder stopped')

def make(start,end):
    for idx in range(start,end):
        if LOCAL:
            while int(SENSOR.with_name("temp1_input").read_text())>71000:
                safe()
                time.sleep(5)
        safe()
        path=Path(f'{idx:02d}.mp4')
        if path.exists() and path.with_suffix('.json').exists():
            continue
        errors=simulate(CASES[idx],Clip(idx))
        Path(f'{idx:02d}.partial.mp4').replace(path)
        path.with_suffix('.json').write_text(json.dumps(dict(case=CASES[idx]['config']['name'],errors=errors,peak=peak)))
        if LOCAL:
            time.sleep(10)

if __name__=='__main__':
    if sys.argv[1]=='preview':
        simulate(CASES[1],Clip(1,True))
    elif sys.argv[1]=='render':
        make(int(sys.argv[2]),int(sys.argv[3]))
