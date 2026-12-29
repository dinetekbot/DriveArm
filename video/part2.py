"""Run from video/ with python part2.py. Part I is never opened for writing."""
from pathlib import Path
from functools import lru_cache
import subprocess as sp
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

os.chdir(Path(__file__).resolve().parent)
Path("build").mkdir(exist_ok=True)
Path("preview").mkdir(exist_ok=True)
ink,teal,gold,muted='#202124','#267c7c','#edac69','#506060'
paper=Image.linear_gradient('L').resize((1920,1080))
paper=ImageOps.colorize(paper,'#f3f0e9','#e6e1d7','#faf8f3')
car=Image.open('../docs/roadster/roadster.jpg').convert('RGB')
cab=Image.open('../docs/roadster/cockpit.jpg').convert('RGB')
with np.load('../outputs/v3/demo-easy/drive-1798448985661307084.accepted.npz') as z:
    rgb,q,u=z['rgb'],z['state'],z['action']
assert len(rgb)==len(q)==len(u) and q.shape[1]==6

@lru_cache(None)
def font(size,weight):
    return ImageFont.truetype('/usr/share/fonts/open-sans/OpenSans-'+weight+'.ttf',size)

def label(x,y,s,size=32,color=ink,weight='Semibold',anchor='ls'):
    d.text((x,y),s,font=font(size,weight),fill=color,anchor=anchor)

def ease(t,start,duration=.45):
    p=max(0,min(1,(t-start)/duration))
    return p*p*(3-2*p)

def shot(src,x,y,w,h,zoom=1,center=(.5,.5)):
    sw,sh=src.size
    scale=min(sw/w,sh/h)/zoom
    a=min(sw-w*scale,max(0,center[0]*sw-w*scale/2))
    b=min(sh-h*scale,max(0,center[1]*sh-h*scale/2))
    out.paste(src.resize((w,h),Image.Resampling.BILINEAR,box=(a,b,min(sw,a+w*scale),min(sh,b+h*scale))),(x,y))

def card(x,y,w,h):
    d.rounded_rectangle((x,y,x+w,y+h),24,fill='#ffffff',outline='#dadbd5',width=2)

def arrow(x,y,end,p):
    if p<=0:return
    e=x+(end-x)*p
    d.line((x,y,e,y),teal,5)
    d.polygon([(e,y-10),(e+16,y),(e,y+10)],teal)

def frames(path,start,count,w,h):
    # Normalize the variable-rate GNOME capture by presentation timestamp.
    cmd=['ffmpeg','-v','error','-threads','1','-ss',str(start),'-i',str(path),'-an',
         '-vf',f'fps=30,scale={w}:{h}:flags=bilinear','-frames:v',str(count),
         '-threads','1','-pix_fmt','rgb24','-f','rawvideo','-']
    with sp.Popen(cmd,stdout=sp.PIPE) as proc:
        for _ in range(count):
            yield Image.frombytes('RGB',(w,h),proc.stdout.read(w*h*3))

teach=frames('../../Videos/Screencasts/Screencast from 2026-12-29 03-12-48.webm',9,540,1916,737)
drive=frames('../outputs/submission/circuits/DriveArm-easy.mp4',1,90,960,738)
def receiver_clip():
    if os.getenv("DRIVEARM_RECEIVER_CLIP"):
        return Path(os.environ["DRIVEARM_RECEIVER_CLIP"])
    clips = list(Path("../outputs/cw-integration").glob("*.mp4"))
    if len(clips) != 1:
        raise SystemExit("Set DRIVEARM_RECEIVER_CLIP to the approved SDK recording.")
    return clips[0]

rx=frames(receiver_clip(),3,240,800,570)
chapters=[(0,'MUJOCO','A physical connection.'),(10,'TEACHING','How do you teach a robot to drive?'),
          (14,'TEACHING','Steering with one finger.'),(25,'DEMONSTRATIONS','Learning from my movements.'),
          (28,'DEMONSTRATIONS','One sample at a time.'),(35,'TRAINING','Fine-tuning SmolVLA.'),
          (41.4,'INFERENCE','From observation to action.'),(47,'CYBERWAVE','Monitoring the digital twin.')]
def compose(t):
    global out,d
    out=paper.copy()
    d=ImageDraw.Draw(out)
    start,chapter,title=next(c for c in reversed(chapters) if t>=c[0])
    for j in range(3):
        x=104+j*16
        d.polygon([(x,98),(x+11,72),(x+22,72),(x+11,98)],gold if j==2 else teal)
    label(178,96,'D R I V E A R M',24,ink,'Bold')
    label(1810,95,'HOW IT WORKS   /   '+chapter,21,muted,anchor='rs')
    label(102,204+round(27*(1-ease(t,start))),title,76)
    if t<10:
        phase=0 if t<4.8 else 1 if t<7.4 else 2
        shot(car if not phase else cab,104,264,1160,725,
             1+.08*ease(t,0,4.8) if not phase else 1+.56*ease(t,5,4.7),(.57,.37))
        for i,(a,b) in enumerate([('MuJoCo','Simulated vehicle'),('SO-101','Robotic arm'),('Steering wheel','Gripper contact')]):
            if phase<i:continue
            y=390+185*i+round(22*(1-ease(t,[0,4.8,7.4][i])))
            d.rectangle((1334,y-42,1342,y+45),gold if i==phase else teal)
            label(1370,y,a,46,teal if i==phase else ink)
            label(1370,y+47,b,30,muted,'Regular')
        if phase==2:
            # Fixed reference in the original cockpit photograph.
            z=1+.56*ease(t,5,4.7)
            x=104+(.505*z-min(z-1,max(0,.57*z-.5)))*1160
            y=264+(.25*z-min(z-1,max(0,.37*z-.5)))*725
            r=65+25*(1-ease(t,7.4))
            d.ellipse((x-r,y-r,x+r,y+r),outline=gold,width=5)
    elif t<28:
        src=next(teach)
        p=ease(t,17.5,.7)*(1-ease(t,23.5,.7))
        shot(src,104,292,1712,660,1+.5*p,(.605,.37))
        if p>.999:
            # Source is a 1916 x 737 desktop capture with the tracking pane in the middle.
            d.rounded_rectangle((728,348,1288,775),13,outline=gold,width=5)
    elif t<35:
        i=300+int((t-28)*10)
        for j,(name,at) in enumerate([('Road image',28),('Joint positions',30.6),('Motor targets',32.4)]):
            if t<at:continue
            x=104+j*580
            y=round(318+44*(1-ease(t,at)))
            card(x,y,550,560)
            label(x+34,y+77,name,41,teal)
            if j==0:
                shot(Image.fromarray(rgb[i]),x+35,y+130,480,300)
                label(x+35,y+505,'RGB   /   Road camera',26,muted)
            else:
                for k,v in enumerate((q if j==1 else u)[i]):
                    yy=y+153+62*k
                    label(x+36,yy,f'Joint {k+1}',28,muted)
                    label(x+508,yy,f'{v:+.5f} rad',31,ink,anchor='rs')
        d.line((104,944,1814,944),'#cbd2ce',5)
        d.line((104,944,104+1710*(t-28)/7,944),teal,6)
        label(104,1000,'Demonstration   /   synchronized sample',27,muted)
    elif t<44:
        train=t<41.4
        p=ease(t,35 if train else 41.4,1.15)
        for j,name in enumerate(['Road image','Joint positions','Motor targets' if train else 'Driving task']):
            y=345+j*180
            card(104,y,435,144)
            if j==0:
                shot(Image.fromarray(rgb[370+int((t-35)*10)]),124,y+22,160,100)
                label(304,y+83,name,29)
            else: label(145,y+85,name,37)
            d.line((539,y+72,610,y+72,610,597),'#89aaaa',4)
        arrow(610,597,721,p)
        d.rounded_rectangle((742,471,1190,723),26,fill=teal)
        label(966,590,'SmolVLA',64,'white',anchor='ms')
        label(966,655,'Fine-tuning' if train else 'Inference',31,'white',anchor='ms')
        a=ease(t,36.5 if train else 41.9,.65)
        arrow(1190,597,1350,a)
        if a>.6:
            card(1370,521,442,152)
            label(1591,611,'Driving policy' if train else 'Motor targets',39,anchor='ms')
        if t>=38:
            label(960,972,'Vision    •    Language    •    Action',44,teal,anchor='ms')
    elif t<47:
        shot(next(drive),104,257,1000,769)
        label(1190,524,'SO-101',61,teal)
        label(1190,602,'Autonomous steering',43)
        label(1190,695,'Recorded live inference',31,muted)
        label(1190,744,'Simulation time',31,muted)
    else:
        shot(next(rx),104,260,1080,770)
        for j,(name,sub,at) in enumerate([('MuJoCo','Simulated SO-101',47),('Python SDK','Cyberwave twin',48.4),('SDK receiver','Joint angles + road video',50.3)]):
            if t<at:continue
            y=391+j*231
            if j:d.line((1265,y-205,1265,y-16),teal,4)
            d.ellipse((1250,y-31,1280,y-1),fill=gold)
            label(1310,y+int(20*(1-ease(t,at))),name,48,teal)
            label(1310,y+55,sub,31,muted,'Regular')
    return out

def render():
    cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','30','-i','-',
         '-vf','format=yuv420p','-c:v','libx264','-threads','3','-preset','veryfast','-crf','17','build/part2.mp4']
    with sp.Popen(cmd,stdin=sp.PIPE) as enc:
        cuts={300,840,1050,1242,1320,1410}
        fade_start=-8
        for n in range(1650):
            frame=compose(n/30)
            if n in cuts:
                prior,fade_start=last,n
            if n-fade_start<8:
                frame=Image.blend(prior,frame,ease(n,fade_start,8))
            last=frame
            enc.stdin.write(frame.tobytes())
    if enc.returncode: raise RuntimeError('encoding failed')

if __name__=='__main__':
    render()
