"""Summarize the locked V1 screen without importing torch or rendering."""
from baseline84 import *
import csv
folder=Path('outputs/stress')
lock=read(Path('outputs/v1-benchmark-lock.json'))
assert read(folder/'screen-manifest.json')==lock['plan']
scores=score(lock,folder)
rows=[]
for case in lock['plan']['scenarios']:
    r=read(folder/(case['config']['name']+'.json'))
    row={**case['config'],'layout':case['layout']}
    for k in ('outcome','status','sim_s','wall_s','warnings','mae_m','peak_m','heading_mae_deg',
              'heading_peak_deg','gap_mm','teacher_Nm','joint_margin_rad','joint_violations',
              'reversals','rms_rad_s','wheel_peak_rad','median_ms','p95_ms','travel_m'):
        row[k]=r[k]
    row.update(r['footprint'])
    row.update(torque_Nm=max(r['peak_Nm']),center_margin=r['center']['clearance_m'],
               recovery_s=(r['recovery'] or {}).get('time_s'),predictions=len(r['trace']))
    rows.append(row)
with (folder/'results84.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
print('reached torque limit', [r['name'] for r in rows if r['torque_Nm']>=3.5])
print('exits',Counter(r['tire'] for r in rows),'finish failures',[r['name'] for r in rows if r['status']=='finish' and r['outcome']!='completed'])
print('distinct layouts',len(set(r['layout'] for r in rows)),sum(r['sim_s'] for r in rows),sum(r['wall_s'] for r in rows))
