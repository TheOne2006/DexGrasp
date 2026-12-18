"""Stream checked winners into the official evaluator, one atomic file per condition."""
import argparse
from collections import deque
import fcntl
import inspect
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

import mujoco
import numpy as np
from DexGrasp.evaluation.generated import replay as direct
from DexGrasp.artifacts import recorded_path
from DexGrasp.artifacts import sha256 as digest
from DexGrasp.evaluation.frozen import save

GROUPS=('A1','A2','B1','B2','D1','D2','G7')
BLOCK=16


def run_one(i, expanded, *, wait_for_lock=True, force_threads=1):
    dst=direct.chunks/f'{i:05d}.npz'
    with (lockdir/f'{i:05d}.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX if wait_for_lock else fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        if dst.exists():
            with np.load(dst) as z:
                assert str(z['identity'])==direct.identity
                np.testing.assert_array_equal(z['indices'],np.arange(i*10,i*10+10))
            return
        start=i//BLOCK*BLOCK
        hashes=[]
        ii=np.arange(10*i,10*i+10)
        direct.poses={}
        for g in GROUPS:
            part=root/'ik-blocks'/g/f'{start:06d}.npz'
            hashes.append(digest(part))
            with np.load(part) as z:
                assert z['rows'][i-start]==rows[i]
                q=z['qpos'][i-start]
                assert q.shape==(10,3,29)
                direct.poses[g]=dict(zip(ii,q,strict=True))
        direct.replay_scene((i,int(obs[i]),ii),expanded,hashes,force_threads=force_threads)


def main():
    global root,lockdir,rows,obs
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('bundle',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--lane',type=int,required=True);p.add_argument('--workers',type=int,required=True)
    p.add_argument('--weights',required=True,help='Relative CPU allocation per lane')
    p.add_argument('--force-threads',type=int,choices=range(1,7),default=1)
    args=p.parse_args();bundle=args.bundle.resolve();root=args.output.resolve()
    workspace=Path(__file__).resolve().parents[3]
    weights=list(map(int,args.weights.split(',')))
    assert min(weights)>0 and 0<=args.lane<len(weights)
    baseline=root.parent
    verified=direct.read(baseline/'verified.json')
    protocol=direct.read(baseline/'replay_protocol.json')
    base_plan=direct.read(bundle/'protocol.json')
    assert digest(baseline/'replay_protocol.json')==verified['protocol']
    assert (mujoco.__version__,np.__version__)==(protocol['mujoco'],protocol['numpy'])
    from DexGrasp.envs.runtime import check_cpu_runtime
    check_cpu_runtime()
    with np.load(bundle/'paired.npz') as z:rows=z['row']
    plan_hash=digest(bundle/'paired.npz')
    assert len(rows)==len(np.unique(rows))==10390 and plan_hash==base_plan['suites']['paired']['sha256']
    data=recorded_path(base_plan['dataset'])
    assert digest(data/'packed.json')==base_plan['packed_sha256']
    obs=np.load(data/'observation_index.npy',mmap_mode='r')[rows]
    direct.spec_order=direct.read(data/'hand/hand_spec.json')['joint_order']
    direct.scenes=direct.read(bundle/'scenes.json')
    direct.hand_xml=workspace/'data/2026-11-13/simulation_assets/hand/sharpa_v2/right_kp.xml'
    bench=workspace/'reference/DexGraspBench'
    direct.backend=direct.load_backend(bench);direct.cfg=direct.load_config(bench);direct.groups=GROUPS
    limits=inspect.signature(direct.backend[1].control_hand_with_interp).parameters
    assert (limits['step_outer'].default,limits['step_inner'].default)==(10,10)
    assert digest(direct.hand_xml)==protocol['hand']
    assert {f:digest(bench/f) for f in protocol['source']}==protocol['source']
    assert subprocess.check_output(['git','-C',str(bench),'rev-parse','HEAD'],text=True).strip()==protocol['bench_commit']
    identity=direct.controller_identity()
    if any(protocol.get(k)!=v for k,v in identity.items()):
        raise RuntimeError("Direct and ranked replays require the same grasp control")
    receipt=dict(baseline=verified['protocol'],plan_sha256=plan_hash,groups=list(GROUPS),**identity,
                 rows=10*len(rows),jobs=len(rows),mujoco=mujoco.__version__,numpy=np.__version__,
                 seconds_per_segment=.4,force_threads=args.force_threads,weights=weights,core=digest(Path(direct.__file__)),
                 driver=digest(Path(__file__)),adapter=digest(Path(inspect.getfile(direct.build_replay))),replay_input='ik-blocks sha256 per group per condition')
    direct.chunks=root/'scenes';direct.chunks.mkdir(parents=True,exist_ok=True)
    lockdir=root/'locks';lockdir.mkdir(exist_ok=True)
    path=root/'replay_protocol.json'
    with (root/'protocol.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if path.exists():assert direct.read(path)==receipt
        else:save(path,receipt)
    direct.identity=digest(path)
    slots=np.random.default_rng(112503).permutation(len(rows))%sum(weights)
    lower,upper=sum(weights[:args.lane]),sum(weights[:args.lane+1])
    pending=set(map(int,np.flatnonzero((slots>=lower)&(slots<upper))))
    assigned=len(pending);total=0;children={};queue=deque();failed=[];last_scan=0.
    with (root/f'replay-lane-{args.lane}.lock').open('a') as lane_lock:
        fcntl.flock(lane_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while pending or queue or children:
            now=time.monotonic()
            if pending and (now-last_scan>5 or not queue and not children):
                ready_blocks=None
                for g in GROUPS:
                    existing={int(f.stem) for f in (root/'ik-blocks'/g).glob('*.npz')}
                    ready_blocks=existing if ready_blocks is None else ready_blocks & existing
                ready=sorted(i for i in pending if i//BLOCK*BLOCK in ready_blocks)
                queue.extend((i,False) for i in ready);pending.difference_update(ready);last_scan=now
            while queue and len(children)<args.workers:
                i,expanded=queue.popleft()
                pid=os.fork()
                if pid==0:
                    try:run_one(i,expanded,force_threads=args.force_threads)
                    except BaseException:
                        traceback.print_exc();os._exit(1)
                    os._exit(0)
                children[pid]=(i,expanded)
            if not children:
                time.sleep(3);continue
            pid,status=os.wait();i,expanded=children.pop(pid)
            if status:
                code=os.waitstatus_to_exitcode(status)
                if code==-11 and not expanded:
                    queue.appendleft((i,True));continue
                failed.append((i,code));print('condition error',i,code,flush=True);continue
            total+=1
            if total%50==0 or total==1:print('conditions',total,'/',assigned,flush=True)
        if failed:
            save(root/f'replay-errors-{args.lane}.json',failed)
            raise RuntimeError(f'{len(failed)} incomplete conditions')
        save(root/f'replay-lane-{args.lane}.json',dict(conditions=total,identity=direct.identity))


if __name__=='__main__':
    main()
