"""Audit every within-condition ranking, then decode just its ten winners."""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import fcntl
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation

from DexGrasp.envs.sharpa_control import CONTROL_POLICY
from DexGrasp.evaluation.generated.decode import install_fk, read
from DexGrasp.artifacts import recorded_path
from DexGrasp.geometry.inverse_kinematics import decode_keypoints
from DexGrasp.evaluation.formal import official_hand
from DexGrasp.artifacts import sha256 as digest
from DexGrasp.evaluation.frozen import save

GROUPS=('A1','A2','B1','B2','D1','D2','G7')
BLOCK=16
BASE_SEED=112503000000


def audit_selection(z, lo, hi):
    row=rows[lo:hi]
    np.testing.assert_array_equal(z['row'],row)
    np.testing.assert_array_equal(z['unit'],units[lo:hi])
    np.testing.assert_array_equal(z['direction'],dirs[lo:hi])
    np.testing.assert_array_equal(z['h32'],depth[lo:hi])
    np.testing.assert_array_equal(z['observation'],obs[lo:hi])
    np.testing.assert_array_equal(z['candidate_id'],np.arange(100))
    np.testing.assert_array_equal(z['noise_seed'],BASE_SEED+100*row[:,None]+np.arange(100))
    score=z['score']
    assert score.shape==(hi-lo,100) and np.isfinite(score).all()
    order=np.argsort(-score,axis=1,kind='stable')
    np.testing.assert_array_equal(z['rank'],np.argsort(order,axis=1)+1)
    np.testing.assert_array_equal(z['selected_id'],order[:,:10])
    assert z['selected_centered_m'].shape==(hi-lo,10,3,21,3)
    return order[:,:10]


def run_block(job):
    g,lo=job
    hi=min(lo+BLOCK,len(rows));path=root/'rank'/g/f'{lo:06d}.npz'
    dst=root/'ik-blocks'/g/path.name
    sha=digest(path)
    if dst.exists():
        with np.load(dst) as q:
            if str(q['source']) != sha or str(q.get('control_policy')) != CONTROL_POLICY:
                raise ValueError('Incompatible IK block, use a fresh output directory')
        return
    n=hi-lo
    q=np.full((n,10,3,29),np.nan)
    errors=np.full((n,10,3),np.nan)
    # 0 finite, 1 missing/unsolved, 2 nonfinite input or result.
    status=np.ones((n,10,3),dtype='u1')
    with np.load(path) as z:
        selected=audit_selection(z,lo,hi)
        keys=z['selected_centered_m']
        identity=json.loads(str(z['identity']))
        assert identity['weight']==weights[g] and identity['plan']==frozen and identity['model']==g
    for i in range(n):
        for j in range(10):
            for k in range(3):
                xyz=keys[i,j,k]
                if not np.isfinite(xyz).all():
                    status[i,j,k]=2
                    continue
                try:
                    fit=decode_keypoints(xyz,hand,dirs[lo+i],enforce_joint_limits=k != 2)
                    quat=Rotation.from_matrix(fit['R']@basis.T).as_quat(scalar_first=True)
                    pose=np.r_[fit['t']+centers[lo+i],quat,fit['q']]
                    err=1000*np.linalg.norm(fit['reconstructed_keypoints']-xyz,axis=1).max()
                    if np.isfinite(pose).all() and np.isfinite(err):
                        q[i,j,k]=pose;errors[i,j,k]=err;status[i,j,k]=0
                    else:status[i,j,k]=2
                except FloatingPointError:
                    status[i,j,k]=2
                except (ValueError,np.linalg.LinAlgError):
                    pass
    temp=dst.with_suffix('.partial')
    with temp.open('wb') as f:
        np.savez(f,control_policy=CONTROL_POLICY,source=sha,rows=rows[lo:hi],ids=selected.astype('u1'),
                 qpos=q,max_mm=errors,status=status)
    temp.replace(dst)


def assemble():
    src_hashes={}; ik_hashes={}; hash_outputs={}
    dest=root/'ik';dest.mkdir(exist_ok=True)
    for g in GROUPS:
        poses=[];err=[];state=[];selected=[]
        for lo in range(0,len(rows),BLOCK):
            rank=root/'rank'/g/f'{lo:06d}.npz';sha=digest(rank)
            with np.load(rank) as z:
                want=audit_selection(z,lo,min(lo+BLOCK,len(rows)))
            chunk=root/'ik-blocks'/g/rank.name
            ik_hashes[str(chunk.relative_to(root))]=digest(chunk)
            with np.load(chunk) as p:
                assert str(p['source'])==sha and str(p['control_policy'])==CONTROL_POLICY
                np.testing.assert_array_equal(p['ids'],want)
                np.testing.assert_array_equal(p['rows'],rows[lo:lo+len(want)])
                src_hashes[str(rank.relative_to(root))]=sha
                poses.append(p['qpos']);err.append(p['max_mm']);state.append(p['status']);selected.append(p['ids'])
        path=dest/(g+'.npz');temp=path.with_suffix('.partial')
        with temp.open('wb') as f:
            np.savez(f,rows=np.repeat(rows,10),units=np.repeat(units,10),selected_id=np.concatenate(selected).ravel(),
                     qpos=np.concatenate(poses).reshape(-1,3,29),max_mm=np.concatenate(err).reshape(-1,3),
                     status=np.concatenate(state).reshape(-1,3),lower=hand.lower,upper=hand.upper)
        temp.replace(path);hash_outputs[g]=digest(path)
    save(dest/'ready.json',dict(control_policy=CONTROL_POLICY,groups=list(GROUPS),aliases={'C1':'B2','C2':'A2'},topk=10,
         plan_sha256=frozen,output_sha256=hash_outputs,rank_sha256=src_hashes, block_sha256=ik_hashes))


def main():
    global root,rows,units,dirs,depth,obs,weights,hand,basis,centers,frozen
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('decode','assemble'));p.add_argument('bundle',type=Path)
    p.add_argument('output',type=Path);p.add_argument('--workers',type=int,default=48)
    p.add_argument('--lane',type=int,default=0);p.add_argument('--lanes',type=int,default=1)
    args=p.parse_args();bundle=args.bundle.resolve();root=args.output.resolve()
    assert 0<=args.lane<args.lanes
    proto=read(bundle/'protocol.json');dataset=recorded_path(proto['dataset'])
    frozen=digest(bundle/'paired.npz');assert frozen==proto['suites']['paired']['sha256']
    weights={g:proto['models']['Full300_'+g]['sha256'] for g in GROUPS}
    with np.load(bundle/'paired.npz') as z:
        rows,units,dirs,depth=(z[k] for k in ('row','unit','dirs','h32'))
    obs=np.load(dataset/'observation_index.npy',mmap_mode='r')[rows]
    centers=np.load(bundle/'centers.npy')[obs]
    hand=official_hand(dataset/'hand/hand_spec.json');install_fk(hand,bundle)
    basis=np.asarray(hand.spec['official_from_grasp_rotation'])
    if args.mode=='assemble':
        assemble();return
    jobs=[(g,lo) for i,lo in enumerate(range(0,len(rows),BLOCK)) if i%args.lanes==args.lane for g in GROUPS]
    for g in GROUPS:(root/'ik-blocks'/g).mkdir(parents=True,exist_ok=True)
    with (root/f'ik-lane-{args.lane}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pending=jobs;running=set();done_count=0
        with ProcessPoolExecutor(args.workers,mp_context=mp.get_context('fork')) as pool:
            while pending or running:
                later=[]
                for job in pending:
                    g,lo=job
                    if len(running)<args.workers*2 and (root/'rank'/g/f'{lo:06d}.npz').exists():
                        running.add(pool.submit(run_block,job))
                    else:later.append(job)
                pending=later
                if running:
                    done,running=wait(running,timeout=3,return_when=FIRST_COMPLETED)
                    for f in done:f.result()
                    done_count+=len(done)
                    if done and done_count%100 < len(done):print('IK shards',done_count,'/',len(jobs),flush=True)
                else:time.sleep(3)
        save(root/f'ik-lane-{args.lane}.json',dict(blocks=done_count,plan=frozen))


if __name__=='__main__':
    main()
