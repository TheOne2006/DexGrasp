"""Cache target-only and joint AL3 inputs. Preserve mixed voxel values via sparse overrides."""
import os,sys,json,time,subprocess
from pathlib import Path
import numpy as np
from cache import sha
C=Path(os.environ['C'])/'tables'

def encode(points,joint):
    import torch
    import MinkowskiEngine as ME
    from DexGrasp.models.backends.fps_triton import farthest_point_indices_triton as fps
    batch=len(points)
    x=points.reshape(batch,-1,3) if joint else points[:,0].contiguous()
    which=fps(points[:,0],128)
    if joint:which=torch.cat((which,1024+fps(points[:,1],128)),1)
    else:which=which.repeat(1,2)
    feat=torch.ones_like(x[...,0])
    feat[:,1024:]=0
    rows=torch.arange(batch,device='cuda')[:,None]
    coords=torch.cat((rows[:,:,None].expand(-1,x.shape[1],-1),x/.025),-1)
    field=ME.TensorField(features=feat.reshape(-1,1).contiguous(),coordinates=coords.reshape(-1,4).contiguous(),
              quantization_mode=ME.SparseTensorQuantizationMode.UNWEIGHTED_AVERAGE,device=x.device)
    sp=field.sparse()
    order=sp.C[:,0].argsort(stable=True)
    grouped=sp.C[order]
    counts=grouped[:,0].long().bincount(minlength=batch)
    inv=field.inverse_mapping(sp.coordinate_map_key).reshape(batch,-1)
    local=order.argsort()[inv.gather(1,which).long()]-(counts.cumsum(0)-counts)[:,None]
    key=sp.coordinate_map_key
    mapping=sp.coordinate_manager.kernel_map(key,key,kernel_size=5)
    stencil=torch.zeros((128,len(order)),dtype=torch.float16,device='cuda')
    features=sp.F[:,0].half()
    for k,pair in mapping.items():
        stencil[k,pair[1].long()]=features[pair[0].long()]
    stencil=stencil[:,order].T.contiguous()
    assert torch.equal(stencil[:,62],features[order])
    # Register only entries with nonbinary point-feature averages.
    loc=torch.nonzero(((stencil>0)&(stencil<1)).flatten(),as_tuple=True)[0]
    vals=stencil.flatten()[loc].cpu().numpy()
    bits=np.packbits((stencil==1).cpu().numpy(),axis=1,bitorder='little')
    n=counts.cpu().numpy()
    start=np.r_[0,n.cumsum()[:-1]]
    xyz=grouped[:,1:].cpu().numpy()
    xyz-=np.repeat((np.minimum.reduceat(xyz,start,axis=0)//16)*16,n,axis=0)
    ext=(np.maximum.reduceat(xyz,start,axis=0)//16+1)*16
    assert np.all((xyz>=0)&(xyz<65535))
    data=np.empty((len(order),24),np.uint8)
    data[:,:6]=np.ascontiguousarray(xyz[:,::-1],dtype='u2').view('u1')
    data[:,6:8]=features[order].cpu().numpy().reshape(-1,1).view('u1')
    data[:,8:]=bits
    loc=loc.cpu().numpy()
    ix=grouped[:,0].cpu().numpy()[loc//128]
    return dict(count=n, extent=ext[:,::-1].copy(),vox=data,token=local.int().cpu().numpy(),
                center=x[rows,which].cpu().numpy(),changes=np.bincount(ix,minlength=batch),
                idx=(loc-start[ix]*128).astype('i4'),val=vals)

def generate(rank,total):
    import torch
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    part=C/f'geom{rank}'
    part.mkdir(exist_ok=True)
    digest=sha(C/'index.json')
    if (part/'ready.json').is_file():
        assert json.loads((part/'ready.json').read_text())['index']==digest
        return
    clouds=np.load(C/'clouds.npy',mmap_mode='r')
    a,b=np.linspace(0,len(clouds),total+1,dtype=int)[rank:rank+2]
    data={}
    t=time.monotonic()
    for start in range(a,b,192):
        points=torch.from_numpy(clouds[start:min(start+192,b)].copy()).cuda()
        for joint in (True,False):
            r=encode(points,joint)
            for k,v in r.items():
                data.setdefault(('joint_' if joint else 'solo_')+k,[]).append(v)
        if (start-a)%3840==0:print(rank,start,b,round(time.monotonic()-t,2),flush=True)
    hashes={}
    for k,v in data.items():
        cat=np.concatenate(v)
        np.save(part/k,cat)
        hashes[k]=sha(part/(k+'.npy'))
        if k in ('joint_extent','joint_count','joint_changes'): print(rank,k,cat.max(0),cat.mean(0),flush=True)
    (part/'ready.json').write_text(json.dumps(dict(index=digest,hashes=hashes,start=int(a),end=int(b))))
if __name__=='__main__':
    if len(sys.argv)>1:
        generate(int(sys.argv[1]),int(sys.argv[2]))
    else:
        devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
        workers=[subprocess.Popen([sys.executable,'-u',__file__,str(i),str(len(devices))],
                   env=dict(os.environ,CUDA_VISIBLE_DEVICES=g)) for i,g in enumerate(devices)]
        results=[w.wait() for w in workers]
        assert not any(results),results
        (C/'geometry.json').write_text(json.dumps([json.loads((C/f'geom{i}/ready.json').read_text()) for i in range(len(devices))]))
