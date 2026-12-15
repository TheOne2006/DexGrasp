"""Full byte audit and cross-check the normalization on independently loaded published HDF5 rows."""
import json,os,hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from cache import sha
C=Path(os.environ['C'])/'tables'
D=Path(os.environ['D'])
info=json.loads((C/'index.json').read_text())
sources=[(C/name,h) for name,h in info['cache'].items()]
for i,part in enumerate(json.loads((C/'geometry.json').read_text())):
    for k,h in part['hashes'].items():
        sources.append((C/f'geom{i}'/(k+'.npy'),h))
def check(pair):
    p,h=pair
    assert sha(p)==h,p
with ThreadPoolExecutor(6) as pool:list(pool.map(check,sources))
print('verified bytes',len(sources),flush=True)
from DexGrasp.data.hdf5 import ThreeStageDataset
ds=ThreeStageDataset(D,'train',0.2,condition_keys=('object_points','scene_points','h32','grasp_direction_cmd'),environment_only=True,training_only=True,batched_tensors=True)
assert len(ds)==5140229
points=np.load(C/'clouds.npy',mmap_mode='r')
labels=np.load(C/'labels.npy',mmap_mode='r')
obs=np.load(C/'obs.npy',mmap_mode='r')
idx=[0,1,576,577,757270,757271,len(ds)-1,*np.random.default_rng(422).integers(len(ds),size=128).tolist()]
examples=ds.__getitems__(idx)
ds.close()
items=examples['condition']
checks=dict(object_points=points[obs[idx],0],scene_points=points[obs[idx],1],h32=labels[idx,192:],grasp_direction_cmd=labels[idx,189:192])
assert np.array_equal(examples['keypoints_gt'].numpy().reshape(len(idx),-1),labels[idx,:189])
for k,v in checks.items():assert np.array_equal(v,items[k].numpy()),k
print(json.dumps(dict(rows=len(idx),cache_files=len(sources),index=sha(C/'index.json'),geometry=sha(C/'geometry.json'),exact=True)))
