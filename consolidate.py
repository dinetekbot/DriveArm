"""Explicit V1+V2 allowlist, resumable calibration and independent dataset checks."""
from pathlib import Path
import json,hashlib,sys,tempfile,os
import numpy as np
import collect, teaching as t, human_dataset as hd, v2

O=Path('outputs').resolve()
BASE=O/'lerobot/right-v2-01'
OUT=O/'lerobot/combined-84'
CACHE=OUT/'labels'
def read(p): return json.loads(p.read_text())
def write(p,obj):
    tmp=p.with_suffix('.partial')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    tmp.replace(p)
def require(ok,msg):
    if not ok: raise ValueError(msg)

def selection():
    old=sorted([e for g in read(BASE/'manifest.json')['groups'].values() for e in g['episodes']],key=lambda e:e['episode'])
    plan=read(v2.TARGET)['demonstrations']
    s=read(O/'v2-progress.json')
    require(len(old)==24 and set(s['accepted'])==set(plan) and len(plan)==60,'selection')
    rows=[]
    for i,e in enumerate(old):
        require(e['episode']==i,'V1 ordering')
        rows.append((f'V1-{i+1:03}',O/'courses'/e['file'],e,'baseline'))
    for k in sorted(plan):
        a,=[a for a in s['attempts'][k] if a['counted']]
        require(a['status']=='accepted' and a['file']==s['accepted'][k],'not selected')
        e=read(v2.FOLDER/a['quality'])
        require(e['demo_id']==k and e['layout']==plan[k]['layout'] and
                json.loads(e['scenario_json'])==plan[k]['config'] and
                e['calibration']=='shoulder-delay50ms-5pass',k)
        rows.append((k,O/'courses-v2'/a['file'],e,plan[k]['skill']))
    reserved,paths,configs=v2.reserved()
    require(len({p.name for _,p,_,_ in rows})==84 and sum(e['frames'] for _,_,e,_ in rows)==16444,'counts')
    for k,p,e,_ in rows:
        require(e['accepted'] and e['split']=='train' and e['layout'] not in reserved and p.is_file(),k)
        collect.gate(e['replay'])
    return rows

def prepare(rows):
    CACHE.mkdir(parents=True,exist_ok=True)
    allow=[dict(id=k,file=p.name,skill=skill,layout=e['layout'],frames=e['frames']) for k,p,e,skill in rows]
    if (OUT/'allowlist.json').exists():require(read(OUT/'allowlist.json')==allow,'selection changed')
    else:write(OUT/'allowlist.json',allow)
    for k,p,e,skill in rows:
        dest=CACHE/(k+'.json')
        if dest.exists():continue
        print(k,flush=True)
        sha=hd.digest(p)
        if 'sha256' in e: require(e['sha256']==sha,k)
        with np.load(p) as z:
            d={key:z[key] for key in z.files if key not in ('rgb','tire_pose')}
        require(str(d['layout'])==e['layout'] and str(d['split'])=='train',k)
        if k.startswith('V2'):
            require(str(d['demo_id'])==k and collect.trajectory(d)==e['trajectory'] and
                    str(d['scenario_json'])==e['scenario_json'],k)
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'outputs/cw7'
            folder.mkdir(parents=True)
            for a in ('assets','mujoco_scene.xml'):(folder/a).symlink_to(O/'cw7'/a)
            cwd=Path.cwd()
            try:
                os.chdir(tmp)
                road,m=collect.restore(d)
            finally: os.chdir(cwd)
        runs,stats=t.reproduce(m,d,max_speed=collect.speed_limit(road),delayed=True)
        actions=hd.labels(d,runs['corrected'],'corrected',m)
        played=t.run(m,arm=actions,speed=d['propulsion'],max_speed=collect.speed_limit(road))
        hd.verify_replay(played,runs['corrected'])
        score=t.metrics(m,d,played)
        if k.startswith('V2'):
            for key in ['xy_peak_mm','wheel_mae_rad','peak_arm_Nm']:
                np.testing.assert_allclose(score[key],e['replay'][key],atol=1e-5,rtol=1e-6)
            collect.gate(score)
        np.save(CACHE/(k+'.npy'),actions)
        write(dest,dict(id=k,sha256=sha,trajectory=collect.trajectory(d),score=score,
            center=v2.center_hash(road),action_hash=hashlib.sha256(actions.tobytes()).hexdigest()))

if __name__=='__main__':
    prepare(selection())
