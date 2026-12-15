"""GPU parity for the weighted first convolution and isolated missing-scene examples."""
import os,json
from pathlib import Path
import numpy as np
import torch
import MinkowskiEngine as ME
from DexGrasp.data.clutter_cache import ClutterTrainingDataset
from DexGrasp.data.device import move_batch
from DexGrasp.models.backends.voxel_stencil import unpack_stencil
from DexGrasp.models.checkpoint import load_model
from DexGrasp.train.optimizers import make_optimizer
from DexGrasp.train.config import load_config
from DexGrasp.models.registry import configure_execution

torch.manual_seed(42)
cfg=load_config(os.environ['O']+'/probes/eager512/config.json',execution_profile='AL3')
model,state=load_model(cfg['initial_checkpoint'],'cuda')
opt=make_optimizer(model,cfg)
counts=[sum(p.numel() for p in g['params']) for g in opt.param_groups]
assert counts==[64988713,7365408]
ds=ClutterTrainingDataset(cfg,0,8,0)
ds2=ClutterTrainingDataset(cfg,0,8,4096)
ix=np.random.default_rng(7).integers(len(ds),size=40)
ds.__getitems__(ix)
def check_resume(a,b):
    for k,v in a.items():
        if torch.is_tensor(v):assert torch.equal(v,b[k]),k
        else:assert v==b[k]
check_resume(ds.__getitems__(ix)['condition'],ds2.__getitems__(ix)['condition'])
vis=np.tile([False,True,True,True,True],8)
batch=move_batch(ds.batch(ix,vis),'cuda')
c=batch['condition']
c['grasp_condition_mode']=torch.arange(len(ix),device='cuda')%4
assert len(c['stencil_value'])>0
x=unpack_stencil(c['voxel_stencil'])
x.flatten().index_copy_(0,c['stencil_index'].long(),c['stencil_value'])
coords=c['voxel_coordinates'][:,[0,3,2,1]].contiguous()
a=ME.SparseTensor(features=c['voxel_features'],coordinates=coords)
layer=model.object_encoder.backbone.conv0p1s1
ref=layer(a).F[a.inverse_mapping.long()]
actual=x[:,:125].float()@layer.kernel.reshape(125,-1)
grad=torch.randn_like(ref)
g1,=torch.autograd.grad(ref,layer.kernel,grad)
g2,=torch.autograd.grad(actual,layer.kernel,grad)
def rel(v,r):return float(((v-r).norm()/r.norm()).detach())
errors=dict(stencil=rel(actual,ref),weight_gradient=rel(g2,g1))
assert max(errors.values())<.0001,errors
clouds=torch.tensor(np.load(Path(cfg['clutter_cache'])/'clouds.npy',mmap_mode='r')[ds.obs[ix]],device='cuda')
with torch.no_grad():
    # Make the new residual nonzero, so masking errors are observable.
    for layer in model.blocks[1::2]:
        layer.cross[1].output.load_state_dict(layer.cross[0].output.state_dict())
    raw={k:c[k] for k in ['grasp_condition_mode','grasp_direction_cmd','h32']}
    x=torch.randn_like(batch['keypoints_gt'])
    t=torch.rand(len(x),device='cuda')
    cached=model.encode(dict(c,voxel_coordinates=coords))
    prediction=model(x,t,cached)
    target=prediction.clone()
    for active in (False,True):
        take=torch.tensor(vis==active,device='cuda')
        subset={k:v[take] for k,v in raw.items()}
        subset['object_points']=clouds[take,0]
        if active:subset['scene_points']=clouds[take,1]
        orig=model.encode(subset)
        assert all(torch.equal(q[take],w) for q,w in zip(cached.centers,orig.centers))
        target[take]=model(x[take],t[take],orig)
        errors['on' if active else 'off']=rel(prediction[take],target[take])
    model.object_encoder.voxel_backend='spconv_stencil'
    sp=model(x,t,model.encode(c))
    errors['indexed_scene_velocity']=rel(sp,target)
    assert max(errors['on'],errors['off'])<.001 and errors['indexed_scene_velocity']<.015,errors
print(json.dumps(dict(params=counts,resume=True,rows=len(ix),overrides=len(c['stencil_index']),relative_errors=errors)))
