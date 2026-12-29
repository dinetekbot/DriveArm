from pathlib import Path
import json, os, subprocess, sys
from v2_score import results, read
ROOT=Path('outputs').resolve()
CASES=results(ROOT,'dev-7500')+results(ROOT,'final-7500')
assert len(CASES)==62 and all(r['v2_sha256']==read(ROOT/'v2-selection.json')['sha256'] for r in CASES)
os.chdir(ROOT/'film7500')
FPS=20

def compile_movie(count=62):
    dest=ROOT/('DriveArm-V2-7500.mp4' if count==62 else f'DriveArm-V2-7500-first-{count}.mp4')
    meta=[';FFMETADATA1',f'title=DriveArm V2 | SmolVLA 7500 | {count} drives',
          'comment=Reconstructed from recorded motor targets. Playback at 2x simulation time.']
    playlist=[]
    audit=[]
    start=0
    toc=['# DriveArm V2 — 7,500 steps','',
         f'{count} trials in [one video]({dest.name}). Playback is twice simulation speed. Each chapter ends with a brief hold. FL and FR indicate the front left and front right tires.','',
         '| Start | Trial | Suite | Scenario | Outcome |','|---|---:|---|---|---|']
    for idx,r in enumerate(CASES[:count]):
        name=r["config"]["name"]
        file=f'{idx:02d}.mp4'
        log=read(Path(file).with_suffix('.json'))
        assert log['case']==name and max(log['errors'])<1e-5
        frames=len(r['trace'])+17
        suite='Development' if idx<46 else 'Held out'
        status='Clean finish' if r['outcome']=='completed' else 'Lane exit'
        title=f'{idx+1:02d} | {suite} | {name} | {status}'
        end=start+frames
        meta.extend(['[CHAPTER]','TIMEBASE=1/20',f'START={start}',f'END={end}',f'title={title}'])
        playlist.append(f"file '{file}'")
        stamp=f'{start//1200:02d}:{start%1200/20:05.2f}'
        toc.append(f'| {stamp} | {idx+1} | {suite} | {name} | {status} |')
        audit.append(dict(**log,suite=suite,frames=frames,start=start/FPS,sha256=r['v2_sha256']))
        start=end
    Path('clips.txt').write_text('\n'.join(playlist)+'\n')
    Path('chapters.txt').write_text('\n'.join(meta)+'\n')
    subprocess.run(['ffmpeg','-nostdin','-v','error','-n','-f','concat','-i','clips.txt','-f','ffmetadata','-i','chapters.txt','-map','0:v:0','-map_metadata','1','-map_chapters','1','-c:v','copy','-movflags','+faststart',str(dest)],check=True)
    info=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_chapters','-show_streams','-of','json',str(dest)]))
    v=info['streams'][0]
    assert int(v['nb_frames'])==start and len(info['chapters'])==count and abs(float(v['duration'])-start/FPS)<.01
    for ch,a in zip(info['chapters'],audit,strict=True):
        assert abs(float(ch['start_time'])-a['start'])<.01
    dest.with_suffix('.md').write_text('\n'.join(toc)+'\n')
    dest.with_suffix('.json').write_text(json.dumps(audit,indent=2))
    print(dest, dest.stat().st_size,start/FPS,len(audit),max(max(a['errors']) for a in audit))

if __name__=='__main__' and sys.argv[1]=='join':
    compile_movie(int(sys.argv[2]) if len(sys.argv)>2 else 62)
