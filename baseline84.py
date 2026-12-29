"""CPU-only freeze and score V1's mandatory benchmark before a V2 training decision."""
from pathlib import Path
import os, json,hashlib,sys,statistics
from collections import Counter

def read(p):return json.loads(p.read_text())

def freeze(root):
    plan=read(root/'stress/plan.json')
    drives=read(root/'lerobot/combined-84/allowlist.json')
    known={d['layout'] for d in drives}
    assert len(known)==67 and len(drives)==84
    assert len(plan['scenarios'])==46 and not known.intersection(x['layout'] for x in plan['scenarios'])
    assert len({x['config']['name'] for x in plan['scenarios']})==46
    return dict(plan=plan,train_layouts=sorted(known),checkpoint_sha256=read(
        Path(os.environ.get("DRIVEARM_V1_VERIFY", root/"v1-run/verified-005000.json")))['sha256']['pretrained_model/model.safetensors'],
        straight_controls=[x['config']['name'] for x in plan['scenarios'] if x['config']['kind']=='straight'])

def score(lock,folder):
    rows=[]
    for case in lock['plan']['scenarios']:
        x=read(folder/(case['config']['name']+'.json'))
        if x['config']!=case['config'] or x['layout']!=case['layout'] or x['checkpoint']!=5000:
            raise ValueError(case['config']['name'])
        rows.append(x)
    def summary(group):
        return dict(n=len(group),outcomes=Counter(x['outcome'] for x in group),
            median_latency_ms=statistics.median(x['median_ms'] for x in group),
            mean_case_mae_m=statistics.mean(x['mae_m'] for x in group),
            mean_compliance=statistics.mean(x['footprint']['compliance'] for x in group),
            min_clearance_m=min(x['footprint']['clearance_m'] for x in group))
    return {**{str(level):summary([x for x in rows if x['config']['level']==level]) for level in range(4)},
            'straight_controls':summary([x for x in rows if x['config']['kind']=='straight']),
            'nonstraight':summary([x for x in rows if x['config']['kind']!='straight'])}

if __name__=='__main__':
    root=Path('outputs')
    lock=root/'v1-benchmark-lock.json'
    if not lock.exists():
        lock.write_text(json.dumps(freeze(root),indent=2))
    if read(lock)!=freeze(root):raise ValueError('Frozen inputs changed')
    if '--score' in sys.argv:print(json.dumps(score(read(lock),root/'stress'),indent=2))
