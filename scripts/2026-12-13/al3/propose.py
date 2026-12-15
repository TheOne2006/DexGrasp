"""Generate fixed-budget, paired Clutter candidates and record IK failures in the denominator."""
import hashlib,os,sys,time,json
from pathlib import Path
import numpy as np
import torch
from DexGrasp.inference.predict import predict
from DexGrasp.models.checkpoint import load_model
from batched_ik import SharpaIK
from common import sha,read,save,arrays
W,V,O=map(lambda k:Path(os.environ[k]),('W','V2','O'))
def cases(split):
    if split=='internal':
        data=W/'aid-internal.npy'
        names=W/'aid-internal.json'
        meta=read(O.parent/'clutter-5m/aux/internal-selection.json')
        assert sha(data)==meta['clouds'] and sha(names)==meta['slots']
        return np.load(data),read(names),210300000
    assert split=='test'
    p=Path(os.environ['C'])
    return np.load(p/'test.npy'),read(p/'test.json'),210400000

def main():
    split,tag,weight,mode=sys.argv[1:5]
    assert mode in ('scene','solo')
    base=O/'evaluation'/split/tag
    base.mkdir(exist_ok=True,parents=True)
    device=torch.device('cuda:0')
    assert torch.cuda.device_count()==1 and '5090' in torch.cuda.get_device_name(0)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    clouds,slots,seed=cases(split)
    assert len(clouds)==len(slots)==(384 if split=='internal' else 2150)
    digest=sha(Path(weight))
    model,state=load_model(weight,device)
    assert state['hand_spec_sha256']==sha(V/'hand/hand_spec.json')
    meta=dict(step=state['step'],checkpoint=digest,mode=mode,split=split,seed=seed,gpu=torch.cuda.get_device_name(0),
              torch=str(torch.__version__),targets=len(slots),K=12,fm_steps=20,grasp_conditions='none',
              clouds=hashlib.sha256(clouds.tobytes()).hexdigest(), slots=slots)
    del state
    ik=SharpaIK(V/'hand/hand_spec.json',device)
    meta['ik']=ik.check()
    start=time.time()
    count=0
    for a in range(0,len(slots),48):
        f=base/f'pack-{a:05d}.npz'
        points=clouds[a:a+48]
        torch.manual_seed(seed+a)
        noise=torch.randn(len(points)*12,*model.cfg.state_shape,device=device)
        noise_sha=hashlib.sha256(noise.cpu().numpy().tobytes()).hexdigest()
        if split=='internal':
            with np.load(O.parent/'clutter-5m/aux/benchmark'/f'clutter-{a:05d}.npz') as ref:
                assert ref['noise'].item()==noise_sha
        if f.exists():
            with np.load(f) as cached:
                assert cached['noise'].item()==noise_sha and cached['model'].item()==digest and cached['mode'].item()==mode
                count+=len(cached['source'])
            continue
        raw={'object_points':points[:,0]}
        if mode=='scene':raw['scene_points']=points[:,1]
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            pred=predict(model,raw,candidates=12,steps=20,noise=noise)
        c,fit,diag=ik.solve(pred)
        assert all(np.isfinite(v).all() for v in (c,fit,diag))
        keep=(diag[:,:,0].max(1)<=.003)&(diag[:,:,2].max(1)<=.003)
        amounts=keep.reshape(-1,12).sum(1)
        count+=keep.sum().item()
        arrays(f,ctrl=c[keep],error=diag[keep,:,0].max(1),source=(np.flatnonzero(keep)%12).astype('i2'),
               offset=np.r_[0,amounts.cumsum()].astype('i4'),noise=noise_sha,model=digest,mode=mode)
        print(tag,a,len(points),count,round(time.time()-start,1),flush=True)
    meta.update(eligible=count,generated=len(slots)*12,elapsed=time.time()-start)
    save(base/'proposed.json',meta)
if __name__=='__main__':main()
