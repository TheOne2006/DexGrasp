"""Verify the published train index against all aligned shards and materialize one shared host cache."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib, io, json, multiprocessing, os, time
import h5py
import numpy as np

D,C = map(lambda k:Path(os.environ[k]), ('D','C'))
def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def materialize(item):
    base, shards = item
    blocks = []
    for key, start, n in shards:
        raw = (D/key).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==checks[key], key
        with h5py.File(io.BytesIO(raw),'r') as f:
            if 'delta-' not in key:
                obj = f['observations/object_points'][:]
                mask = f['observations/scene_mask'][:]
                assert (mask.sum(1)==512).all() and (mask<=1).all()
                env = f['observations/scene_points'][:][mask==0].reshape(len(mask),1536,3)[:,:1024]
                scenes = np.array([int(x[1:]) for x in f['observations/scene_id'][:]])
                assert set(scenes) <= allowed
            else:
                assert f.get('observations',getlink=True).filename==Path(base).name
            g=f['grasps']
            ref=g['observation_index'][:]
            assert n==len(ref)
            y=np.concatenate((g['keypoints_gt'][:].reshape(n,189),g['grasp_direction_cmd'][:],g['h32'][:]),1)
            assert (y[:,-1]>=0).all() and np.allclose(np.linalg.norm(y[:,189:192],axis=1),1.,atol=2e-5)
            blocks.append((start,n,ref,y))
    ref = np.concatenate([b[2] for b in blocks])
    used, mapping=np.unique(ref,return_inverse=True)
    assert used[0]>=0 and used[-1]<len(obj)
    origin=obj.mean(1,dtype=np.float64).astype('f4')
    points=(np.stack((obj[used],env[used]),axis=1)-origin[used,None,None,:])/0.2
    assert np.isfinite(points).all()
    j=0
    for start,n,ids,y in blocks:
        k=y[:,:189].reshape(n,3,21,3)
        k[:]=(k-origin[ids,None,None,:])/0.2
        assert np.isfinite(y).all()
        labels[start:start+n]=y
        j+=n
    return [(a,n) for a,n,_,_ in blocks], points, mapping

def assemble():
    global checks, allowed, labels
    checks = {k:v for v,k in (s.split('  ',1) for s in (D/'SHA256SUMS').read_text().splitlines())}
    required = ['manifest.json','reports/verification.json','hand/hand_spec.json','splits/train.jsonl']
    for k in required:
        assert sha(D/k)==checks[k]
    manifest=json.loads((D/'manifest.json').read_text())
    audit=json.loads((D/'reports/verification.json').read_text())
    assert manifest['state']=='ready' and manifest['counts']==audit['splits']
    assert all(audit[k]==0 for k in ('test_id_overlap','test_sha_overlap','test_geom_overlap','duplicate_grasps_per_slot'))
    allowed=set(manifest['training_scenes'])
    count=audit['splits']['train']
    N,M=count['labels'],count['solved_targets']
    assert N==5140229 and M==273195 and len(allowed)==67614
    groups={}
    previous=None
    with (D/'splits/train.jsonl').open('rb') as f:
        for pos,line in enumerate(f):
            key, ind=line[10:-2].split(b'","grasp_index":')
            if key!=previous:
                previous=key
                name=key.decode()
                assert name.startswith(('shards/train-', 'shards/delta-train-')) and name in checks
                current=[name,pos,0]
                groups.setdefault(name.replace('delta-',''),[]).append(current)
            assert int(ind)==current[2]
            current[2]+=1
    assert pos+1==N
    items=[(k,sorted(v,key=lambda t:'delta-' in t[0])) for k,v in groups.items()]
    assert all(v[0][0]==k for k,v in items)
    print('index',N,M,len(items),flush=True)
    def create(name,shape,dtype):
        import mmap
        size=int(np.prod(shape))*np.dtype(dtype).itemsize
        return np.ndarray(shape,dtype=dtype,buffer=mmap.mmap(-1,size))
    labels=create('labels',(N,193),'f4')
    obs=create('obs',(N,),'i4')
    clouds=create('clouds',(M,2,1024,3),'f4')
    a=0
    with ProcessPoolExecutor(10,mp_context=multiprocessing.get_context('fork')) as executor:
        for i,(blocks,cloud,ids) in enumerate(executor.map(materialize,items),1):
            clouds[a:a+len(cloud)]=cloud
            t=0
            for pos,n in blocks:
                obs[pos:pos+n]=ids[t:t+n]+a
                t+=n
            a+=len(cloud)
            if i%100==0:print(i,a,time.time(),flush=True)
    assert a==M and len(np.unique(obs))==M
    for name,array in (('labels',labels),('obs',obs),('clouds',clouds)):
        np.save(C/(name+'.npy'),array)
        print('saved',name,flush=True)
    evidence=dict(schema_version=2, root=str(D.resolve()), train_rows=N, observations=M, scale=.2,
                  checked_shards=sum(map(len,groups.values())),sources={k:checks[k] for k in required},
                  hand_spec_sha256=checks['hand/hand_spec.json'],sha256sums=sha(D/'SHA256SUMS'),
                  cache={k:sha(C/k) for k in ('clouds.npy','labels.npy','obs.npy')})
    (C/'index.json').write_text(json.dumps(evidence,indent=2))
    print(evidence)
if __name__=='__main__':
    assemble()
