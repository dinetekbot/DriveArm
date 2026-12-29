"""Prepare an rsync allowlist and sanitized selection metadata, without copying raw frames."""
from pathlib import Path
import json,zipfile
def read(path):return json.loads(Path(path).read_text())
dest=Path('outputs/stage84')
dest.mkdir(exist_ok=True)
rows=read('outputs/lerobot/combined-84/allowlist.json')
progress=read('outputs/v2-progress.json')
old=read('outputs/lerobot/right-v2-01/manifest.json')
files='consolidate.py export84.py collect.py teaching.py vehicle.py bodywork.py steering.py stress.py stress_suite.py roads.py human_dataset.py policy_data.py v2.py outputs/autonomy/trials.csv outputs/stress/plan.json outputs/v2-curriculum.json outputs/cw7/mujoco_scene.xml outputs/lerobot/combined-84/allowlist.json'.split()
files+=['outputs/cw7/assets/','outputs/lerobot/combined-84/labels/']
chosen={}
assert len(rows)==len({e['file'] for e in rows})==84
for r in rows:
    k=r['id']
    folder=Path('outputs/courses-v2' if k.startswith('V2') else 'outputs/courses')
    p=folder/r['file']
    assert p.parent==folder and p.is_file()
    with zipfile.ZipFile(p) as z:
        assert not any('cam' in s or 'web' in s for s in z.namelist())
    files.append(str(p))
    if k.startswith('V2'):
        a,=[v for v in progress['attempts'][k] if v['counted']]
        assert a['status']=='accepted' and a['file']==r['file']==progress['accepted'][k]
        chosen[k]=[a]
        files.append(str(folder/a['quality']))
assert len(chosen)==60
(dest/'v2-progress.json').write_text(json.dumps(dict(accepted=progress['accepted'],attempts=chosen)))
old['rejected']={}
(dest/'manifest.json').write_text(json.dumps(old))
(dest/'files').write_text('\n'.join(files)+'\n')
