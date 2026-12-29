"""Audit the newly calibrated V1 runs. Bound every projected tire by its enclosing sphere."""
from consolidate import selection, CACHE, write, np, collect, t, tempfile, Path, os, O, read
from vehicle import CORNERS, BASE, TIRE, TRACK

def clearance(q,road):
    w,x,y,z=q[:,3:7].T
    rot=np.stack([1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),2*(x*y+z*w),
                  1-2*(x*x+z*z),2*(y*z-x*w)],axis=1).reshape(-1,2,3)
    bounds=[]
    for side,end in CORNERS.values():
        hub=q[:,:2]+rot@np.array([side*TRACK/2,end*BASE/2,TIRE-t.vehicle.DECK])
        bounds.append(float(road.width-abs(road.lateral(hub)).max()-np.hypot(.038,TIRE)))
    assert min(bounds)>0
    return min(bounds)

rows=selection()
results=[]
with tempfile.TemporaryDirectory() as tmp:
    folder=Path(tmp)/'outputs/cw7'
    folder.mkdir(parents=True)
    for a in ('assets','mujoco_scene.xml'):(folder/a).symlink_to(O/'cw7'/a)
    os.chdir(tmp)
    for key,p,e,_ in rows[:24]:
        with np.load(p) as d:
            road,m=collect.restore(d)
            r=t.run(m,arm=np.load(CACHE/(key+'.npy')),speed=d['propulsion'],capture_tires=True)
            active=clearance(r['qpos'],road)
            teaching=clearance(d['qpos'],road)
            assert road.locate(r['qpos'][-1,:2])[0]>=7.95
            np.testing.assert_allclose(t.metrics(m,d,r)['xy_peak_mm'],read(CACHE/(key+'.json'))['score']['xy_peak_mm'])
            results.append(dict(id=key,active_lower_m=active,teaching_lower_m=teaching))
            print(key,active,teaching)
write(O/'v1-lane-recheck.json',results)
