from clear_data import *
def case(meta,arm,worker,inbox,reply,phy,policy):
    import solve_c
    start=time.time();cpu=time.process_time()
    scene=scene_for(meta);sid=scene['id'];n=scene['n']
    root=O/str(sid)/arm
    if (root/'DONE.json').exists():return read(root/'DONE.json')['case']
    root.mkdir(parents=True,exist_ok=True);save(root/'scene.json',scene)
    obs=Observation(scene);sim=phy.create(scene)
    assert sim.m.actuator_forcelimited.all() and not sim.m.actuator_ctrllimited.any()
    steps=[];pilot=meta in FIRST
    for i in range(3*n):
        before=sim.state();p=before['poses'];a=before['active']
        if not a.any():break
        d=root/f'{i:03d}'
        if (d/'info.json').exists():
            with np.load(d/'before.npz') as f:assert all(np.array_equal(f[k],v) for k,v in before.items())
            with np.load(d/'after.npz') as f:sim.restore(dict(f))
            steps.append(read(d/'info.json'))
            if steps[-1]['status']=='unknown':break
            continue
        if d.exists():
            with np.load(d/'before.npz') as f:assert all(np.array_equal(f[k],v) for k,v in before.items())
            assert not (d/'trace.npz').exists() and not (d/'after.npz').exists()
        else:
            d.mkdir();arrays(d/'before.npz',**before)
        t=time.monotonic();u=time.process_time()
        vis=policy.visibility(scene,p,a) if arm=='Visibility' else None
        rng=seed(1,sid,i);slots=policy.plan(arm,a,vis,rng)
        assert np.array_equal(slots,np.flatnonzero(a)) if arm.startswith('E2') else len(slots)==1
        w=time.monotonic();pts=obs.batch(p,a,slots,i);seeds=[seed(2,sid,i,int(j)) for j in slots]
        key=f'{sid}/{arm}/{i}';v=time.monotonic()
        reuse=(d/'input.npz').exists()
        if reuse:
            with np.load(d/'input.npz') as f:
                assert np.array_equal(f['points'],pts) and np.array_equal(f['slots'],slots) and np.array_equal(f['seeds'],seeds)
                scores=f['scores'];slot,attempt=map(int,policy.choose(arm,slots,scores));score=float(f['actual_score'])
                assert slot==f['slot'] and attempt==f['attempt']
                ctrl=f['ctrl'];valid=bool(f['valid']);assert valid
            gpu=read(d/'gpu.json') if (d/'gpu.json').is_file() else {'rank':None,'gen':0.,'score':0.}
            r=v;ik=0.
        else:
            inbox.put((worker,key,seeds,pts))
            ident,noise,raw,scores,gpu=reply.get();assert ident==key
            r=time.monotonic()
            valid=False;slot=attempt=-1;score=None;err='invalid prediction'
            ctrl=np.full((3,29),np.nan);diag=np.empty(0)
            if np.isfinite(scores).all() and np.isfinite(raw).all():
                slot,attempt=map(int,policy.choose(arm,slots,scores))
                idx=int(np.flatnonzero(slots==slot)[0]);score=float(scores[idx,attempt])
                assert attempt==np.argmax(scores[idx]) and 0<=score<=1
                ctrl,diag,valid,err=solve_c.solve(raw[idx,attempt])
                assert valid==np.isfinite(ctrl).all()
                if valid:assert ((ctrl[:2,7:]>=solve_c.hand.lower-1e-6)&(ctrl[:2,7:]<=solve_c.hand.upper+1e-6)).all()
            ik=time.monotonic()-r
            save(d/'gpu.json',gpu)
            arrays(d/'input.npz',scene_id=sid,arm=arm,step=i,seed=rng,slots=slots,visibility=[] if vis is None else vis,poses=p,active=a,slot=slot,attempt=attempt,actual_score=np.nan if score is None else score,scores=scores,points=pts,seeds=seeds,noise=noise,raw=raw,ctrl=ctrl,diag=diag,valid=valid)
        if valid:
            info,trace=sim.step(slot,ctrl)
            arrays(d/'trace.npz',**trace)
            if info['status']!='unknown':
                assert info['torque_checks']>0 and np.isfinite(trace['qpos']).all()
                au=trace["torque"]; assert np.isfinite(au).all() and au[:,0].min()>0 and au[:,3].max()<=1e-8 and (au[:,2]<=sim.m.actuator_forcerange[:,1]+1e-9).all()
                info["saturated"]=int(au[:,4].sum())
                assert np.all(np.diff(trace['time_s'])>=0)
        else:info=dict(status='unknown',reason=err or 'invalid IK',removed=None,fallen=[],multi=False,timings={})
        after=sim.state();arrays(d/'after.npz',**after)
        rem=info['removed'];st=info['status']
        assert st in ('success','failure','unknown') and (st=='success')==(rem is not None)
        expected=a.copy()
        for j in info['fallen']+([] if rem is None else [rem]):
            assert expected[j];expected[j]=False
        assert np.array_equal(expected,after['active'])
        info.update(reused_input=reuse,step=i,slot=slot,attempt=attempt,actual_score=score,targets=len(slots),remaining=int(expected.sum()),gpu=gpu,wrong=rem is not None and rem!=slot,policy_s=w-t,observe_s=v-w,queue_gpu_s=r-v,ik_s=ik,wall_s=time.monotonic()-t,cpu_s=time.process_time()-u,end=time.time())
        if pilot and i==0 and valid:
            info['reference']=phy.benchmark(scene,slot,ctrl)
        save(d/'info.json',info);steps.append(info)
        if st=='unknown':break
    item=dict(scene_id=sid,recipe=meta['recipe'],arm=arm,n=n,path=str(root),attempts=len(steps),unknown=bool(steps and steps[-1]['status']=='unknown'),removed=sum(x['removed'] is not None for x in steps),start=start,end=time.time(),cpu=time.process_time()-cpu)
    save(root/'DONE.json',dict(case=item,steps=steps))
    return item

def work(worker,tasks,inbox,reply,done):
    cores=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,[cores[worker%len(cores)]])
    phy=module('physics-23');policy=module('policy-27')
    while True:
        job=tasks.get()
        if job is None:return
        done.put(case(*job,worker,inbox,reply,phy,policy))
