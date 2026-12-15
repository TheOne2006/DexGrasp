"""Scene-conditioned Clutter FM adaptation. Launch through DexGrasp.data.generation.jobs.run."""
import json,os,sys,time,math
from pathlib import Path

def train(cfg,torch,np,model,source):
    from common import save,sha,read
    from DexGrasp.train.objectives import fm_loss
    O=Path(os.environ['AUX']);T=Path(os.environ['RT'])/'data';output=Path(os.environ['MODELS'])
    source_info=read(O/'training-index.json')
    for key,expected in source_info['cache'].items():assert sha(T/(key+'.npy'))==expected
    clouds,pose,ref=[np.load(T/(k+'.npy'),mmap_mode='r') for k in ('cloud','target','obs')]
    assert len(pose)==len(ref)==source_info['count'] and len(clouds)==source_info['observations']
    assert source_info['official_overlap']==source_info['smoke_overlap']==0
    assert source_info['hand']==source['hand_spec_sha256']
    model.requires_grad_(False)
    for layer in model.blocks:
        if len(layer.cross)!=2:continue
        for module in (layer.cross[1],layer.context_norms[1],layer.norms[2],layer.modulations[2],layer.biases[1]):
            module.requires_grad_(True)
    trainable=[p for p in model.parameters() if p.requires_grad]
    count=sum(p.numel() for p in trainable)
    assert count==7365408,count
    model.train()
    for encoder in model.feature_encoders():encoder.eval()
    opt=torch.optim.AdamW(trainable,lr=cfg['lr'],weight_decay=0.,fused=True)
    rng=np.random.default_rng(cfg['seed']);torch.manual_seed(cfg['seed'])
    begin=time.monotonic();n=cfg['batch']
    print('Training',count,'of',sum(p.numel() for p in model.parameters()),'params','batch',n,'steps',cfg['steps'],flush=True)
    def atom(p,doc):
        tmp=p.with_suffix('.incomplete')
        torch.save(doc,tmp)
        tmp.replace(p)
    cursor=0
    if (output/'resume.pt').exists():
        z=torch.load(output/'resume.pt',map_location='cpu',weights_only=False)
        assert z['index']==cfg['training'] and z['batch']==n
        model.load_state_dict(z['model'],strict=True);opt.load_state_dict(z['optimizer'])
        cursor=z['step'];rng.bit_generator.state=z['rng'];torch.cuda.set_rng_state(z['cuda'])
        del z
    with (O/'metrics.jsonl').open('a',buffering=1) as f:
        for step in range(cursor+1,cfg['steps']+1):
            ix=rng.integers(len(ref),size=n)
            pts=torch.from_numpy(clouds[ref[ix]]).cuda()
            gt=torch.from_numpy(pose[ix]).cuda()
            b=dict(condition=dict(object_points=pts[:,0].contiguous(),scene_points=pts[:,1].contiguous(),
                   grasp_condition_mode=torch.zeros(n,device='cuda',dtype=torch.long)),keypoints_gt=gt)
            alpha=max(0.,(step-cfg['warmup'])/(cfg['steps']-cfg['warmup']))
            lr=cfg['lr']*(.2+.8*step/cfg['warmup']) if step<=cfg['warmup'] else cfg['lr_end']+.5*(cfg['lr']-cfg['lr_end'])*(1+math.cos(math.pi*alpha))
            for group in opt.param_groups:group['lr']=lr
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss=fm_loss(model,b)
            if not torch.isfinite(loss):raise RuntimeError('invalid training objective')
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(trainable,1.,error_if_nonfinite=True)
            if float(norm)>100:raise RuntimeError(('gradient norm',step,float(norm)))
            opt.step()
            if step<=5 or step%10==0:
                row=dict(step=step,loss=float(loss.detach()),grad=float(norm),lr=lr,examples=step*n,elapsed=round(time.monotonic()-begin,3),
                    peak_gib=round(torch.cuda.max_memory_allocated()/2**30,3))
                f.write(json.dumps(row)+'\n');print(row,flush=True)
            if step in (100,500,1000,2500,5000):
                assert all(torch.isfinite(p).all() for p in trainable)
                record={k:source[k] for k in ['schema','method','model_config','hand_spec_sha256','transfer']}
                record.update(step=step,global_step=step,model=model.state_dict(),
                   data_identity=dict(index_sha256=cfg['training'],source_sha256=cfg['source_weight_sha256'],train_rows=len(ref),hand_urdf_sha256=source['data_identity']['hand_urdf_sha256']),
                   fine_tune={k:cfg[k] for k in ['batch','seed','lr','steps','algorithm','execution_code','git_head']})
                checkpoint=output/f'step_{step:06d}.pt'
                atom(checkpoint,record)
                atom(output/'resume.pt',dict(model=record['model'],optimizer=opt.state_dict(),step=step,batch=n,index=cfg['training'],rng=rng.bit_generator.state,cuda=torch.cuda.get_rng_state()))
                save(O/f'step_{step:06d}.json',dict(path=checkpoint.name,sha256=sha(checkpoint),step=step))
    save(O/'trained.json',dict(steps=cfg['steps'],batch=n,trainable=count,wall_s=round(time.monotonic()-begin,3)))

def main():
    cfg=json.loads(Path(sys.argv[1]).read_bytes())
    proof=json.loads(Path(os.environ['DEXONOMY_PID_RECEIPT']).read_bytes())
    assert proof['status']=='PASS' and proof['local_pid']==os.getpid() and proof['gpu_uuid']==cfg['gpu_uuid']
    import torch
    import numpy as np
    from common import sha
    from DexGrasp.models.checkpoint import load_model
    assert torch.cuda.device_count()==1 and '5090' in torch.cuda.get_device_name(0)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    assert cfg['training']==sha(Path(os.environ['AUX'])/'training-index.json')
    assert cfg['source_weight_sha256']==sha(Path(cfg['start_checkpoint']))
    if cfg['role']=='adapt':
        model,source=load_model(cfg['start_checkpoint'],'cuda:0')
        assert model.cfg.optional_environment and model.cfg.use_scene and model.cfg.optional_grasp_conditions
        train(cfg,torch,np,model,source)
    else:
        from aid_inference import run
        run(cfg)
if __name__=='__main__':main()
