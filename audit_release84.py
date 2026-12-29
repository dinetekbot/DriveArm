"""Independent action provenance and held-out checks. Read-only dataset access."""
import numpy as np
import json, hashlib
from pathlib import Path
from export84 import selection, OUT, CACHE, read, write, hd, v2
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from collections import Counter

rows=selection()
assert len(set(x[2]['layout'] for x in rows))==67
layouts,paths,signatures=v2.reserved()
ds=LeRobotDataset("drivearm/train",root=OUT/'train',video_backend="pyav",
                   delta_timestamps={hd.ACTION:[i/10 for i in range(50)]})
stats=ds.meta.stats
def check(t):return hashlib.sha256(t.tobytes()).hexdigest()
seen=[]
for k in [hd.ACTION,hd.STATE]:
    assert ds.features[k]['names']==hd.JOINTS
    print(k,'mean',stats[k]['mean'],'std',stats[k]['std'])
print('image mean',stats[hd.IMAGE]['mean'],'std',stats[hd.IMAGE]['std'])
for i,(key,path,e,skill) in enumerate(rows):
    c=read(CACHE/(key+'.json'))
    if c['center'] in paths:seen.append(key)
    assert e['layout'] not in layouts
    with np.load(path) as d:
        n=e['frames']
        a=np.load(CACHE/(key+'.npy'))
        assert check(a)==c['action_hash']
        np.testing.assert_array_equal(d['reference'][49::50],d['requested'])
        np.testing.assert_allclose(d['time'][d['obs_index']],np.arange(n)/10,atol=1e-8,rtol=0)
        if 'scenario_json' in d:
            from stress_suite import Case
            assert v2.signature(Case(**json.loads(str(d['scenario_json'])))) not in signatures
        # Uniform anchor and both boundaries with true LeRobot padding.
        ep=ds.meta.episodes[i]
        for j in [0,n//2,n-1]:
            row=ds[int(ep['dataset_from_index'])+j]
            assert row[hd.ACTION].shape==(50,6) and int(row['episode_index'])==i
            np.testing.assert_array_equal(row['action_is_pad'].numpy(),np.arange(50)>=n-j)
            np.testing.assert_array_equal(row[hd.ACTION].numpy(),a[np.minimum(j+np.arange(50),n-1)])
print('Shared centers',seen)
print('PASS all 84 chunk boundaries')
