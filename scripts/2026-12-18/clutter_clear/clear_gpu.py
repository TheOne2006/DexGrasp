"""Resident AL3 and E2, dynamic target microbatches, explicit noise identity."""
from clear_data import *
import queue

def infer(rank,uuid,inbox,replies):
    os.environ['CUDA_VISIBLE_DEVICES']=uuid
    for k in ('TRITON_CACHE_DIR','CUDA_CACHE_PATH','TORCH_EXTENSIONS_DIR','TORCHINDUCTOR_CACHE_DIR','XDG_CACHE_HOME'):
        os.environ[k]=str(B/'cache'/k/uuid.replace(':','_'))
    t=time.monotonic()
    import torch
    from DexGrasp.inference.predict import predict
    from DexGrasp.models.checkpoint import load_model
    assert torch.cuda.device_count()==1
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    device=torch.device('cuda:0')
    meta=CONFIG['e2']
    assert sha(meta['api'])==meta['api_sha256']
    api=load('clear60_e2',meta['api'])
    assert sha(meta['weight'])==meta['weight_sha256'] and sha(meta['fixture'])==meta['fixture_sha256']
    e2=api.load(meta['weight'],device)
    with np.load(meta['fixture']) as f:
        p=api.score(e2,f['object_points'],f['scene_points'],f['raw'])
        np.testing.assert_allclose(p,f['scores'],atol=1e-4,rtol=1e-4)
        np.testing.assert_array_equal(np.argsort(-p,axis=1,kind='stable'),f['order'])
        err=float(abs(p-f['scores']).max())
    weight=CONFIG['g2']
    assert sha(weight['path'])==weight['sha256']
    model,state=load_model(weight['path'],device)
    assert state['step']==weight['step'] and state['hand_spec_sha256']==sha(V/'hand/hand_spec.json')
    assert model.cfg.optional_environment and model.cfg.optional_grasp_conditions
    del state
    save(B/f'gpu-{rank}.json',dict(time=time.time(),pid=os.getpid(),uuid=uuid,cold=time.monotonic()-t,fixture_error=err,torch=str(torch.__version__),g2=weight['sha256'],e2=meta['weight_sha256']))
    log=open(B/f'gpu-{rank}-{os.getpid()}.jsonl','x',buffering=1)
    while True:
        x=inbox.get()
        if x is None:break
        jobs=[x];count=len(x[3]);until=time.monotonic()+.012
        while count<5:
            try:z=inbox.get(timeout=max(0.,until-time.monotonic()))
            except queue.Empty:break
            assert z is not None
            jobs.append(z);count+=len(z[3])
        rows=np.concatenate([item[3] for item in jobs])
        seeds=[s for item in jobs for s in item[2]]
        assert rows.shape==(count,2,1024,3)
        values=[];scores=[];noises=[];gen=score=0.;sizes=[]
        for lo in range(0,count,5):
            t=time.monotonic();pts=rows[lo:lo+5]
            n=torch.cat([torch.randn(100,*model.cfg.state_shape,generator=torch.Generator(device=device).manual_seed(s),device=device) for s in seeds[lo:lo+5]])
            noises.append(n.cpu().numpy().reshape(len(pts),100,*model.cfg.state_shape))
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                result=predict(model,{'object_points':pts[:,0],'scene_points':pts[:,1]},candidates=100,steps=20,noise=n)
            raw=result.float().cpu().numpy().reshape(len(pts),100,3,21,3)
            gen+=time.monotonic()-t;values.append(raw);sizes.append(len(pts))
            t=time.monotonic()
            good=np.isfinite(raw).all((1,2,3,4));p=np.full((len(pts),100),np.nan,'f4')
            if good.any():p[good]=api.score(e2,pts[good,0],pts[good,1],raw[good])
            scores.append(p);score+=time.monotonic()-t
        v,p,n=map(np.concatenate,(values,scores,noises));offset=0
        rec=dict(rank=rank,targets=count,gen=gen,score=score,batches=sizes,keys=[x[1] for x in jobs],time=time.time())
        log.write(json.dumps(rec)+chr(10))
        for worker,key,seeds,points in jobs:
            end=offset+len(points);s=slice(offset,end)
            replies[worker].put((key,n[s],v[s],p[s],dict(rank=rank,gen=gen*len(points)/count,score=score*len(points)/count)))
            offset=end
    log.close()
