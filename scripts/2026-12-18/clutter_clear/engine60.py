from clear_data import *
from clear_gpu import infer
from clear_cpu import work
import multiprocessing as mp,queue

def audit(items):
    seen={};obs={};ref=[];timings=[];full=[]
    assert len(items)==len(FIRST)*len(ARMS)
    for it in items:
        root=Path(it['path']);steps=read(root/'DONE.json')['steps'];sid=it['scene_id']
        for row in steps:
            i=row['step'];path=root/f'{i:03d}'
            with np.load(path/'input.npz') as f:
                for j,slot in enumerate(f['slots']):
                    key=sid,i,int(slot);h=asset(f['noise'][j])
                    assert seen.setdefault(key,h)==h
                    if not i:
                        h=asset(f['points'][j]);assert obs.setdefault(key,h)==h
                assert f['valid'] and np.isfinite(f['scores']).all()
            if i==0:
                ref.append(row['reference']['old_to_lift']['seconds'])
                full.append(row['reference']['old_including_six']['seconds'])
                timings.append(row['timings'])
    return dict(time=time.time(),cases=len(items),paired_noise_keys=len(seen),initial_observations=len(obs),unknown=sum(x['unknown'] for x in items),old_lift=sum(ref),old_full=sum(full),continuous_lift=sum(t['lift_s'] for t in timings),continuous=sum(t['total_s'] for t in timings),timings=timings)

def main():
    ctx=mp.get_context('spawn');workers=CONFIG['cpu_workers']
    tasks,inbox,done=[ctx.Queue() for _ in range(3)]
    replies=[ctx.Queue() for i in range(workers)]
    gpu=[ctx.Process(target=infer,args=(i,uuid,inbox,replies)) for i,uuid in enumerate(CONFIG['gpu_devices'])]
    cpu=[ctx.Process(target=work,args=(i,tasks,inbox,replies[i],done)) for i in range(workers)]
    children=[];items=[];start=time.time()
    try:
        for p in gpu+cpu:p.start();children.append(p)
        for pilot,group in [(True,FIRST),(False,sorted([m for m in SCENES if m not in FIRST],key=lambda m:-m['n']))]:
            for m in group:
                for arm in ARMS:tasks.put((m,arm))
            for _ in range(len(group)*4):
                while True:
                    try:item=done.get(timeout=1);break
                    except queue.Empty:assert all(p.is_alive() for p in children),'worker exited'
                items.append(item)
                index=dict(start=start,updated=time.time(),cases=items)
                if len(items)>=8:save(B/'REPLAY.json',index)
                if len(items)==1 and not (B/'FIRST.json').exists():save(B/'FIRST.json',index)
                print(len(items),item,flush=True)
            if pilot:
                proof=audit(items);save(B/'PILOT.json',proof);print(proof)
                assert proof['unknown']<len(FIRST)*len(ARMS) and proof['initial_observations']==sum(x['n'] for x in FIRST)
        assert len({(x['scene_id'],x['arm']) for x in items})==len(SCENES)*len(ARMS)
        for _ in cpu:tasks.put(None)
        for _ in gpu:inbox.put(None)
        for p in children:p.join(90);assert p.exitcode==0
    finally:
        for p in children:
            if p.is_alive():p.terminate()
        for p in children:p.join(5)
if __name__=='__main__':main()
