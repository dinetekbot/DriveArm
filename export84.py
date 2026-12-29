"""Export only frozen IDs with a validated calibration cache, then audit every frame."""
from consolidate import BASE, OUT, CACHE, selection, read, write, require
import collect, human_dataset as hd, policy_data as contract, v2
import hashlib, sys, json
import numpy as np
from collections import Counter


def inputs(rows):
    seen=set()
    seen_files=set()
    _,paths,configs=v2.reserved()
    for i,(key,path,entry,skill) in enumerate(rows):
        cache=read(CACHE/(key+'.json'))
        a=np.load(CACHE/(key+'.npy'),allow_pickle=False)
        require(cache['id']==key and cache['sha256']==hd.digest(path) and cache['sha256'] not in seen_files,key)
        require(a.dtype==np.float32 and a.shape==(entry['frames'],6) and np.isfinite(a).all(),key)
        require(cache['action_hash']==hashlib.sha256(a.tobytes()).hexdigest(),key)
        collect.gate(cache['score'])
        d=hd.load(path)
        hd.check_source(d)
        require(len(d['rgb'])==len(a) and str(d['traffic'])=='right-v2' and str(d['split'])=='train',key)
        require(collect.trajectory(d)==cache['trajectory'] and cache['trajectory'] not in seen,key)
        np.testing.assert_array_equal(a[:,1:],d['arm_q'][50::50,1:].astype('f'))
        require(abs(a[:,0]).max()<=.110001,key)
        if cache['center'] in paths:
            require(i<24 and entry['kind']=='straight','overlap '+key)
        seen_files.add(cache['sha256'])
        seen.add(cache['trajectory'])
        yield i, key, path, entry, skill, cache, d, a


def export(rows):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.utils import write_info
    dest=OUT/'train'
    if dest.exists():raise FileExistsError(dest)
    ds=LeRobotDataset.create(repo_id='drivearm/train',root=dest,robot_type='so101_follower',
                             fps=10,features=hd.FEATURES,use_videos=False)
    groups={}
    for i,key,path,e,skill,c,d,a in inputs(rows):
        print('write',key,flush=True)
        hd.add_episode(ds,d,a)
        group=groups.setdefault(e['layout'],dict(split='train',episodes=[]))
        group['episodes'].append(dict(id=key,episode=i,accepted=True,split='train',layout=e['layout'],
            kind=e['kind'],seed=e['seed'],skill=skill,file=path.name,frames=len(a),sha256=c['sha256'],
            target_hash=c['action_hash'],calibration='shoulder-delay50ms-5pass',replay=c['score']))
    ds.finalize()
    ds.meta.info['splits']={'train':'0:84'}
    write_info(ds.meta.info,dest)
    write(OUT/'manifest.json',dict(train_only=True,available=['train'],groups=groups,rejected={}))


def verify(rows):
    ds=contract.read(OUT/'train')
    require(len(ds)==16444 and ds.num_episodes==84 and ds.fps==10 and
        ds.meta.info['splits']=={'train':'0:84'} and ds.meta.info['codebase_version']=='v3.0','metadata')
    require(set(ds.features)==set(hd.FEATURES)|{'timestamp','index','frame_index','episode_index','task_index'},'schema')
    frames=Counter()
    episodes=Counter()
    states=[];actions=[];jumps=[];weights=[]
    index=0
    for i,key,path,e,skill,c,d,a in inputs(rows):
        ep=ds.meta.episodes[i]
        require((ep['dataset_from_index'],ep['dataset_to_index'])==(index,index+len(a)),key)
        q=d['arm_q'][d['obs_index']].astype('f')
        for j in range(len(a)):
            r=ds[index+j]
            require(int(r['index'])==index+j and int(r['episode_index'])==i and
                int(r['frame_index'])==j and abs(float(r['timestamp'])-j/10)<1e-5
                and int(r['task_index'])==0 and r['task']==hd.TASK,key)
            require(np.array_equal(np.rint(r[hd.IMAGE].numpy().transpose(1,2,0)*255),d['rgb'][j])
                    and np.array_equal(r[hd.STATE].numpy(),q[j]) and np.array_equal(r[hd.ACTION].numpy(),a[j]),key)
        states.append(q);actions.append(a);jumps.append(abs(np.diff(a,axis=0)))
        weights.append([index+round(k*(len(a)-50)/63) for k in range(64)])
        index+=len(a)
        episodes[skill]+=1;frames[skill]+=len(a)
        print('verified',key,flush=True)
    for k,values in ((hd.STATE,states),(hd.ACTION,actions)):
        require(ds.features[k]['names']==hd.JOINTS,k)
        contract.check_stats(ds,k,np.concatenate(values))
    rgb=ds.meta.stats[hd.IMAGE]
    require(np.isfinite(rgb['mean']).all() and (np.asarray(rgb['std'])>0).all(),'image statistics')
    def stats(x):
        return dict(mean=x.astype(float).mean(0).tolist(),std=x.astype(float).std(0).tolist(),
                    percentiles=np.percentile(x,[0,1,50,99,100],axis=0).tolist())
    report=dict(frames=frames,episodes=episodes,layouts=len(set(e['layout'] for _,_,e,_ in rows)),
        kinds=Counter(e['kind'] for _,_,e,_ in rows),action=stats(np.concatenate(actions)),
        abs_step=stats(np.concatenate(jumps)),act_minus_state=stats(np.concatenate(actions)-np.concatenate(states)),
        v1=stats(np.concatenate(actions[:24])),v2=stats(np.concatenate(actions[24:])))
    write(OUT/'quality.json',report)
    write(OUT/'balanced-starts.json',weights)
    write(OUT/'checksums.json',{str(p.relative_to(OUT)):hd.digest(p) for p in sorted(OUT.rglob('*'))
        if p.is_file() and p.name!='checksums.json'})
    print('Verified',index,'frames')

if __name__=='__main__':
    rows=selection()
    if '--verify-only' not in sys.argv:export(rows)
    verify(rows)
