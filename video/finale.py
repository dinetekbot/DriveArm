"""DriveArm III + IV. Run via finale.sh. Durations in seconds, at 30 fps."""
import os, json, subprocess as sp, zipfile, shutil
from pathlib import Path
from functools import lru_cache
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
os.chdir(Path(__file__).resolve().parent)
cv2.setNumThreads(1)
B=Path('build/final')
B.mkdir(exist_ok=True,parents=True)
Path('preview').mkdir(exist_ok=True)
D=[4,8,8,14,22,8,11]
F=[round(x*30) for x in D]
assert sum(F)<=75*30 and all(x>0 for x in F)
titles=['Taking the wheel','01 — Left turn','02 — Right turn','03 — Connecting turns','04 — Complex road','05 — Beyond current limits','DriveArm']
# Cue times relative to the approved 75-second edit. Stretch with scene timing.
cues=[
(0,3.2,"Now that the robot has learned\nfrom human demonstrations,"),
(3.2,6,"it's time to let it take the wheel."),
(6.4,10.4,"For this proof of concept,\nI trained the system to drive"),
(10.4,14.3,"on the right-hand side of a two-way road,"),
(14.3,18.3,"negotiating both left and right turns."),
(20.4,24.3,"But driving requires more than\nexecuting isolated movements."),
(25,28.4,"The robot must continuously observe the road,"),
(28.4,32.6,"adjust its steering and navigate successive curves."),
(47.8,51.6,"On these two routes, DriveArm completed"),
(51.6,55.5,"the entire journey without leaving its lane."),
(56,59.5,"More demanding closed circuits remain a challenge,"),
(59.5,64,"opening the door to further research\ninto generalization and adaptation."),
(64,67.4,"DriveArm is a first step towards robots"),
(67.4,70.4,"that can learn to operate the machines we already use."),
(70.4,72.6,"Today, steering. Tomorrow, acceleration,"),
(72.6,75,"braking and more complex driving environments.")]
def stamp(t):
    ms=round(1000*t)
    return f'00:{ms//60000:02}:{ms//1000%60:02},{ms%1000:03}'
def subs(name,offset):
    def at(t):return stamp(offset+np.interp(t,[0,4,12,20,34,56,64,75],np.cumsum([0]+F)/30))
    (B/(name+'.en.srt')).write_text(''.join(
        f'{i}\n{at(a)} --> {at(b)}\n{s}\n\n' for i,(a,b,s) in enumerate(cues,1)))
subs('Finale',0)
subs('DriveArm-Final',100)
sources=[None,Path('../outputs/film7500/46.mp4'),Path('../outputs/film7500/47.mp4')]
reports={}
for i,(route,tag,name) in enumerate([('easy','6bd6e6fa','Training S'),('normal','6c6ce1a0','Long Weave'),('hard','0134d34a','Orchard Square XL')],3):
    path=B/(route+'.mp4')
    with zipfile.ZipFile(f'../DriveArm-v2-{route}-{tag}.zip') as z:
        reports[i]=r=json.loads(z.read('result.json'))
        assert r['circuit']==name and r['clean']==(i!=5)
        assert r['weights_sha256'].startswith('213b4c447531')
        with z.open(f'v2-{route}.mp4') as src,path.open('wb') as dst:
            shutil.copyfileobj(src,dst)
    sources.append(path)
ink,teal,gold,gray='#202124','#267c7c','#edac69','#506060'
from PIL import ImageOps
paper=ImageOps.colorize(Image.linear_gradient('L').resize((1920,1080)),'#f3f0e9','#e6e1d7','#faf8f3')
@lru_cache(None)
def font(n,w):
    return ImageFont.truetype('/usr/share/fonts/open-sans/OpenSans-'+w+'.ttf',n)
def text(x,y,s,n,c=ink,w='Semibold',anchor='ls'):
    draw.text((x,y),s,font=font(n,w),fill=c,anchor=anchor)
def ease(p):
    p=max(0,min(p,1))
    return p*p*(3-2*p)
def plate(i,t=10):
    global draw
    im=paper.copy()
    draw=ImageDraw.Draw(im)
    for j in range(3):
        x=104+j*16
        draw.polygon([(x,98),(x+11,72),(x+22,72),(x+11,98)],gold if j==2 else teal)
    text(178,96,'D R I V E A R M',24,ink,'Bold')
    text(1810,95,'AUTONOMOUS DRIVING   /   V2-7500' if i<6 else 'CYBERWAVE   /   COHORT 3',21,gray,anchor='rs')
    if i in (0,6):
        p=ease(t/.8)
        draw.rectangle((108,320,108+int(92*p),329),gold)
        text(100,465+round(18*(1-p)),titles[i],125 if i==6 else 112,ink,'Bold')
        if i==0:
            for j,s in enumerate(['SmolVLA','SO-101','Steering wheel']):
                x=[108,580,1000][j]
                a=ease((t-.55-.6*j)/.45)
                if a:
                    text(x,634+int(26*(1-a)),s,56,teal)
                    if j:
                        xx=x-135
                        draw.line((xx,616,xx+82*a,616),gold,6)
                        draw.polygon([(xx+82*a,605),(xx+97*a,616),(xx+82*a,627)],gold)
        else:
            text(106,538,'Embodied Autonomous Driving',43,teal,'Regular')
            text(108,700,'Built by Brouhane Boni Gomina',43)
            text(108,763,'Cyberwave Builders Program — Cohort 3',34,gray,'Regular')
            text(108,873,'github.com/dinetekbot/DriveArm',39,teal,'Bold')
    else:
        text(102,199+int(19*(1-ease((t+20/30)/.42))),titles[i],70)
        if i<3:
            note=f'Autonomous motor replay   /   {2*counts[i]/20/(F[i]/30):.2f}× simulation'
        elif i==5: note='Recorded evaluation   /   Final seconds   /   1× simulation'
        else: note=f'Recorded evaluation   /   {reports[i]["sim_s"]/(F[i]/30):.2f}× simulation'
        text(1810,193,note,29,gray,anchor='rs')
        for x,y,s in [(104,259,'Vehicle view'),(1270,259,'Cockpit view'),(1270,684,'Policy vision')]:
            text(x,y,s,26,teal,'Bold')
        if i>=3:
            r=reports[i]
            x=900
            name=r['circuit']
            text(x,369,name.split(' XL')[0],38)
            if i==5:text(x,417,'XL',38)
            text(x,479,f'{r["lap_m"]:.1f} m  /  {r["route_type"]} road',26,gray)
            a=ease(t/.65)
            if a:
                draw.rectangle((x,535,x+int(300*a),540),gold)
                for j,(title,v) in enumerate([('Route completion',min(1,r['progress_m']/r['lap_m'])),('Lane compliance',r['compliance'])]):
                    y=601+160*j+int((1-a)*23)
                    text(x,y,title,28,gray)
                    text(x,y+78,('100%' if v==1 else f'{v:.{j+1}%}'.replace(' ','')),59,teal)
                text(x,956,'Incomplete' if i==5 else 'Clean finish',40,'#9c4a27' if i==5 else teal,'Bold')
    return cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2BGR)
def paste(dst,img,x,y,w,h):
    cv2.resize(img,(w,h),dst=dst[y:y+h,x:x+w],interpolation=cv2.INTER_LINEAR)
counts={}
def scene(i):
    n=F[i]
    if i in (0,6):
        for k in range(n):
            if k<=66: frame=plate(i,k/30)
            yield frame
        return
    cap=cv2.VideoCapture(str(sources[i]))
    counts[i]=total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    assert total>0
    start=max(0,total-round(n*cap.get(cv2.CAP_PROP_FPS)/30)) if i==5 else 0
    if start: cap.set(cv2.CAP_PROP_POS_FRAMES,start)
    prev=start-1
    for k in range(n):
        idx=start+round((total-start-1)*k/(n-1))
        while prev<idx:
            ok,f=cap.read()
            if not ok: raise ValueError(sources[i])
            prev+=1
        if k<=13 or (i>=3 and 20<=k<=41): base=plate(i,(k-20)/30)
        frame=base.copy()
        if i<3:
            paste(frame,f[78:638,16:808],104,278,1120,792)
            arm,road=f[78:350,823:1264],f[382:636,823:1264]
        else:
            paste(frame,f[56:696,:640],104,278,754,754)
            arm,road=f[:240,640:],f[330:530,640:]
        h=round(504*arm.shape[0]/arm.shape[1])
        paste(frame,arm,1270,278,504,h)
        paste(frame,road,1270,700,504,round(504*road.shape[0]/road.shape[1]))
        yield frame
    cap.release()
def render():
    cmd='ffmpeg -y -v error -f rawvideo -s 1920x1080 -pix_fmt bgr24 -r 30 -i - -an -vf format=yuv420p -c:v libx264 -threads 3 -preset veryfast -crf 17 build/final/visual.mp4'
    with sp.Popen(cmd.split(),stdin=sp.PIPE) as p:
        for i in range(7):
            print(titles[i],flush=True)
            for k,frame in enumerate(scene(i)):
                # Keep every driving frame unobscured. Ease only the editorial cards.
                if i==0 and k>=F[i]-10:
                    frame=cv2.addWeighted(frame,1-ease((k-F[i]+10)/10),cv2.cvtColor(np.asarray(paper),cv2.COLOR_RGB2BGR),ease((k-F[i]+10)/10),0)
                if i==6 and k<12:frame=cv2.addWeighted(last,1-ease(k/12),frame,ease(k/12),0)
                p.stdin.write(memoryview(frame))
                if i==5:last=frame
    if p.returncode:raise RuntimeError('Video export failed')
if __name__=='__main__':render()
