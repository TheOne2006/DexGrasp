"""Reuse the v800 static model across official poses and preserve per-world journals."""
import copy
import hashlib
import os
from pathlib import Path as P

import mujoco
import numpy as np

from DexGrasp.data.generation.tabletop_t1.records import encode
from . import pose_eval25 as ev


def seal(p,v):
 assert not p.exists()
 t=p.with_suffix('.tmp')
 with t.open('x') as f:f.write(encode(v)+'\n');f.flush();os.fsync(f.fileno())
 os.rename(t,p)
 fd=os.open(p.parent,os.O_DIRECTORY|os.O_RDONLY)
 try:os.fsync(fd)
 finally:os.close(fd)
def journal(path,v):
 with path.open('a') as f:f.write(encode(v)+'\n');f.flush();os.fsync(f.fileno())

def static_sha(p):return hashlib.sha256(P(p).read_bytes()).hexdigest()
def shared(first,path,scene):
 h=copy.copy(first);m=h._model
 name=scene['task']['obj_name'];obj=scene['scene'][name];pose=np.array(obj['pose'],np.float32)
 assert scene['task']['type']=='slide' and scene['task']['distance']==.1 and np.array_equal(scene['task']['axis'],[0,0,1])
 assert np.array_equal(obj['scale'],first.tabletop_scene['scene'][name]['scale'])
 for a,b in zip([v for v in scene['scene'].values() if v['type']=='plane'],[v for v in first.tabletop_scene['scene'].values() if v['type']=='plane'],strict=True):
  for k in ('pose','size'):assert np.array_equal(a.get(k),b.get(k)),(k,a.get(k),b.get(k))
 h.tabletop_scene=scene
 h.tabletop_identity=dict(first.tabletop_identity,scene_path=str(P(path).resolve()),scene_sha256=static_sha(path),scene_id=scene.get('scene_id',str(path)),pose=pose.tolist())
 h._obj_init_qpos=pose.copy()
 h._data=d=mujoco.MjData(m)
 d.qpos[-7:]=pose
 mujoco.mj_forward(m,d)
 return h

class Bank:
 def __init__(self,base,hosts):
  self.base=base;self.hosts=hosts
 @property
 def cache_stats(self):return self.base.cache_stats
 def bind(self,indices):
  x=self.base.bind([0]*len(indices))
  x.geom_maps=list(x.geom_maps)*len(self.hosts)
  x.inverse_geom_maps=list(x.inverse_geom_maps)*len(self.hosts)
  return x
OriginalFactory=ev.WarpFactory
class SharedFactory(OriginalFactory):
 def __init__(self,hosts,capacities):
  assert len(set(id(h._model) for h in hosts))==1 and len(set(id(h._data) for h in hosts))==len(hosts)
  super().__init__([hosts[0]],capacities)
  self.bank=Bank(self.bank,hosts)
  s=self.bank.cache_stats
  assert s['bank_scenes']==s['static_upload_count']==s['carrier_model_builds']==1
  assert s['mesh_assets']==hosts[0]._model.nmesh
  proof=dict(poses=len(hosts),models=1,data=len(hosts),meshes=s['mesh_assets'],upload=s['static_upload_count'],carrier=s['carrier_model_builds'],bytes=s['static_model_gpu_bytes'])
  print('STATIC25 '+encode(proof),flush=True)
 def __call__(self,hosts,indices,**kwargs):
  b=super().__call__(hosts,indices,**kwargs)
  if 'starts' in kwargs:
   init=np.stack([hosts[i]._obj_init_qpos for i in indices]).astype(np.float32)
   assert np.array_equal(b.data.qpos.numpy()[:,-7:],init)
  return b
