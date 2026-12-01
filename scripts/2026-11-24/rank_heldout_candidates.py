"""Generate, score and retain ten proposals separately for every frozen held-out row."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import numpy as np
import torch

from DexGrasp.inference.likelihood import integrate
from DexGrasp.artifacts import recorded_path
from DexGrasp.models.checkpoint import load_model
from DexGrasp.inference.sampling import repeat_context
from DexGrasp.artifacts import sha256 as digest
from DexGrasp.models.registry import configure_execution

POOL = 100
KEEP = 10
BLOCK = 16
BASE_SEED = 112503000000
GROUPS = ('A1','A2','B1','B2','D1','D2','G7')


def scored(model, group, cond, noise, probe):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        with torch.no_grad():
            ctx = repeat_context(model.encode(cond, cache_kv=True), POOL)
        if group != 'G7':
            state, prior, change = integrate(lambda x,t:model(x,t,ctx), noise, probe, 5)
            return model.cfg.absolute_state(state), prior + change
        grasp, prior, change = integrate(lambda x,t:model.grasp(x,t,ctx), noise[:,1], probe[:,1], 5)
        with torch.no_grad():
            hidden = model.grasp.features(grasp, grasp.new_ones(len(grasp)), ctx)
        frames = [None, grasp, None]
        for j, flow in ((0,model.pregrasp),(2,model.squeeze)):
            with torch.no_grad():
                features = flow.prepare(hidden, ctx.tokens[0], True)
            delta, pr, det = integrate(lambda x,t:flow(x,t,grasp,features), noise[:,j], probe[:,j], 5)
            prior += pr
            change += det
            frames[j] = grasp + delta
        return torch.stack(frames, dim=1), prior + change


def rank_block(model, group, rows, dirs, h32, points):
    seeds = BASE_SEED + rows[:,None] * POOL + np.arange(POOL, dtype=np.int64)
    values, probes = [], []
    for seed in seeds.ravel():
        rng = torch.Generator(device='cpu').manual_seed(int(seed))
        x = torch.randn((3,21,3), generator=rng)
        values.append(x)
        probes.append((torch.randint(0,2,x.shape,generator=rng)*2-1).float())
    cond = dict(object_points=torch.from_numpy(points).cuda(), grasp_direction_cmd=torch.from_numpy(dirs).cuda())
    if 'h32' in model.cfg.condition_keys:
        cond['h32'] = torch.from_numpy(h32).cuda()
    pose, score = scored(model, group, cond, torch.stack(values).cuda(), torch.stack(probes).cuda())
    scores = score.float().cpu().numpy().reshape(-1,POOL)
    if not np.isfinite(scores).all():
        raise FloatingPointError(f'Undefined ranking score for {group} rows {rows}')
    order = np.argsort(-scores, axis=1, kind='stable')
    keep = order[:,:KEEP]
    ranks = np.argsort(order, axis=1) + 1
    idx = keep + POOL*np.arange(len(rows))[:,None]
    xyz = (pose[idx] * model.cfg.coord_scale_m).float().detach().cpu().numpy()
    return dict(noise_seed=seeds, score=scores, rank=ranks.astype('u1'),
                selected_id=keep.astype('u1'), selected_centered_m=xyz)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('bundle',type=Path); p.add_argument('output',type=Path)
    p.add_argument('model',choices=GROUPS)
    p.add_argument('--lane',type=int,default=0); p.add_argument('--lanes',type=int,default=1)
    p.add_argument('--batch',type=int,default=4)
    args=p.parse_args()
    assert 0 <= args.lane < args.lanes and args.batch > 0
    bundle = args.bundle.resolve()
    root = args.output.resolve()
    if not (root.parent/'verified.json').is_file():
        raise ValueError('Direct baseline requires complete audited coverage')
    protocol=json.loads((bundle/'protocol.json').read_text())
    frozen=protocol['suites']['paired']['sha256']
    assert digest(bundle/'paired.npz') == frozen
    dataset=recorded_path(protocol['dataset'])
    with np.load(bundle/'paired.npz') as plan:
        rows,dirs,h32,units=(plan[k] for k in ('row','dirs','h32','unit'))
    assert rows.shape==(10390,) and len(np.unique(rows))==len(rows)
    assert np.array_equal(np.unique(units,return_counts=True)[1],np.full(1039,10))
    obs=np.load(dataset/'observation_index.npy',mmap_mode='r')[rows]
    cloud=np.load(dataset/'object_points.npy',mmap_mode='r')
    phases=np.load(dataset/'h32.npy',mmap_mode='r')
    np.testing.assert_array_equal(phases[rows],h32)
    np.testing.assert_array_equal(np.load(dataset/'grasp_direction_cmd.npy',mmap_mode='r')[rows],dirs)
    record=protocol['models']['Full300_'+args.model]
    ck=recorded_path(record['checkpoint'])
    assert digest(ck)==record['sha256']
    torch.set_num_threads(1)
    model,state=load_model(ck,'cuda')
    assert state['step']==record['optimizer_step'] and state['method']=='fm'
    configure_execution(model,dict(state['config'],compile_transformer=False));del state
    model.eval().requires_grad_(False)
    folder=root/'rank'/args.model
    folder.mkdir(parents=True,exist_ok=True)
    ident=json.dumps(dict(model=args.model,weight=record['sha256'],plan=frozen,steps=5,
                          code=digest(Path(__file__)),seed=BASE_SEED,torch=str(torch.__version__),
                          batch=args.batch,block=BLOCK),sort_keys=True)
    with (folder/f'lane-{args.lane}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for block in range(args.lane,(len(rows)+BLOCK-1)//BLOCK,args.lanes):
            lo=block*BLOCK; hi=min(lo+BLOCK,len(rows))
            dst=folder/f'{lo:06d}.npz'
            if dst.is_file():
                with np.load(dst) as old:
                    assert str(old['identity'])==ident and np.array_equal(old['row'],rows[lo:hi])
                continue
            pieces=[]
            for j in range(lo,hi,args.batch):
                sl=slice(j,min(j+args.batch,hi))
                pieces.append(rank_block(model,args.model,rows[sl],dirs[sl],h32[sl],np.array(cloud[obs[sl]])))
            values={k:np.concatenate([part[k] for part in pieces]) for k in pieces[0]}
            tmp=dst.with_suffix('.partial')
            with tmp.open('wb') as f:
                np.savez(f,row=rows[lo:hi],unit=units[lo:hi],direction=dirs[lo:hi],
                         observation=obs[lo:hi],h32=h32[lo:hi],candidate_id=np.arange(POOL,dtype='u1'),
                         identity=ident,**values)
            os.replace(tmp,dst)
            if block % (10*args.lanes) == args.lane:
                print(args.model,lo,hi,flush=True)


if __name__=='__main__':
    main()
