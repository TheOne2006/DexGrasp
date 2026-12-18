"""Use the Clutter replay protocol on every IK-admissible candidate (including failed extractions)."""
import os,sys,time,json,multiprocessing
from pathlib import Path
from collections import Counter
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mujoco as mj
import engine as e
from candidates import screen
from common import read,save
from partitions import filename
from model_report import role
from playback import LABELS,STRESS,METRICS,mode,native

O=Path(os.environ['O'])
V=e.V
@lru_cache(None)
def scenes(tag):
    return [json.loads(line) for line in (V/'scenes'/(tag+'.jsonl')).read_text().splitlines()]

def one(i):
    sid,j,oid=meta['slots'][i]
    scene=scenes(filename(sid))[sid%50]
    assert scene['split']==split and scene['id']==sid and e.catalog[scene['assets'][j]]['oid']==oid
    assert oid not in train_ids and j in scene.get('targets',range(scene['n']))
    sim=e.simulator(scene)
    row,sub=divmod(i,48)
    pack=packs[row]
    l,u=pack['offset'][sub:sub+2]
    ctrl=pack['ctrl'][l:u]
    trial=dict(scene=sid,slot=j,object=oid,recipe=scene['recipe'],role=role(scene,j),
               status=[-1]*12,passed=[False]*12,quiet=[False]*12,axes=[None]*12,metrics=[None]*12)
    if len(ctrl):
        world,entry,lift,_,_=screen(sim,j,(ctrl,e.keys(ctrl),pack['error'][l:u],pack['source'][l:u]))
        for z,src in enumerate(pack['source'][l:u]):
            code,metrics,axes,ph,trace=sim.execute(j,world[z],float(entry[z]),lift)
            assert trial['status'][src]==-1
            trial['status'][src]=int(code)
            trial['passed'][src]=bool(code==0 and (axes==500).all())
            trial['quiet'][src]=bool(trial['passed'][src] and metrics[6]<=.020 and metrics[7]<=15)
            trial['axes'][src]=axes.tolist()
            trial['metrics'][src]=metrics.tolist()
    if reference:
        prior=read(old/f'trial-{i:04d}.json')
        # The reference pack supplies identical inputs for A/B runs. Compare
        # trajectories only if that pack used the same execution policy.
        if prior.get('grasp_control', 'open') == mode():
            ref=prior['clutter']
            assert trial['passed']==ref['passed'] and trial['status']==ref['status'],i
    return trial

if __name__=='__main__':
    split,tag,workers=sys.argv[1:4]
    assert mj.__version__=='4.1.0' and STRESS==500
    root=O/'evaluation'/split/tag
    root.mkdir(parents=True,exist_ok=True)
    old=O.parent/'clutter-5m/aux/benchmark'
    reference=(split=='internal' and tag=='j2')
    if reference:
        hist=read(old.parent/'comparison-gpu.json')
        meta=dict(slots=read(e.W/'aid-internal.json'),**hist['models']['clutter'])
    else:
        meta=read(root/'proposed.json')
        assert meta['split']==split and meta['K']==12 and meta['fm_steps']==20 and meta['grasp_conditions']=='none'
    n=len(meta['slots'])
    assert n==(384 if split=='internal' else 2150)
    e.catalog={int(k):v for k,v in read(V/'assets/catalog.json').items()}
    e.hand=e.URDFHand(V/'hand/hand_spec.json')
    e.frame=np.asarray(e.hand.spec['official_from_grasp_rotation'])
    train_ids={r['oid'] for r in read(e.W/'bank.json')}
    packs=[]
    for a in range(0,n,48):
        pack=e.load(old/f'clutter-{a:05d}.npz' if reference else root/f'pack-{a:05d}.npz')
        assert pack['model'].item()==meta['checkpoint']
        if split=='internal':
            assert pack['noise'].item()==e.load(old/f'clutter-{a:05d}.npz')['noise'].item()
        packs.append(pack)
    start=time.monotonic()
    records=[]
    with ProcessPoolExecutor(int(workers),mp_context=multiprocessing.get_context('fork')) as pool:
        for i,trial in enumerate(pool.map(one,range(n)),1):
            records.append(trial)
            if i%64==0:print(tag,i,round(time.monotonic()-start,1),flush=True)
    pos=sum(sum(t['passed']) for t in records)
    quiet=sum(sum(t['quiet']) for t in records)
    solved=sum(any(t['passed']) for t in records)
    reasons=Counter('ik' if k<0 else 'strict' if p else 'load' if k==0 else LABELS[k]
                    for t in records for k,p in zip(t['status'],t['passed']))
    assert meta['eligible']==12*n-reasons['ik'] and meta['generated']==12*n
    result=dict(tag=tag,checkpoint=meta['checkpoint'],split=split,targets=n,generated=n*12,
                eligible=meta['eligible'],positive=pos,quiet=quiet,solved=solved,
                gsr=pos/(12*n),osr12=solved/n,failures_and_success=reasons,
                mujoco=mj.__version__,native=native(e.W/'replay.so').fingerprint,seconds=time.monotonic()-start,
                metric_names=METRICS,grasp_control=mode())
    save(root/'trials.json',records)
    save(root/'summary.json',result)
    print(result)
