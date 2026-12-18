"""Use newly available CPU slots on unclaimed ranked conditions with the recorded protocol."""
import argparse
import inspect
from collections import deque
import os
from pathlib import Path
import traceback

import mujoco
import numpy as np
import replay_ranked_heldout as ranked
from DexGrasp.artifacts import recorded_path
from DexGrasp.artifacts import sha256 as digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('bundle',type=Path); p.add_argument('output',type=Path)
    p.add_argument('--workers',type=int,required=True);p.add_argument('--seed',type=int,required=True)
    a=p.parse_args();root=a.output.resolve();bundle=a.bundle.resolve();workspace=Path(__file__).resolve().parents[3]
    direct=ranked.direct
    protocol=direct.read(root/'replay_protocol.json')
    if any(protocol.get(k)!=v for k,v in direct.controller_identity().items()):
        raise RuntimeError("Cannot assist a different grasp control mode or version")
    assert digest(Path(direct.__file__))==protocol['core'] and digest(Path(ranked.__file__))==protocol['driver']
    assert (mujoco.__version__,np.__version__)==(protocol['mujoco'],protocol['numpy'])
    assert digest(Path(inspect.getfile(direct.build_replay))) == protocol['adapter']
    base=direct.read(root.parent/'replay_protocol.json')
    bench=workspace/'reference/DexGraspBench'
    assert {f:digest(bench/f) for f in base['source']}==base['source']
    direct.hand_xml=workspace/'data/2026-11-13/simulation_assets/hand/sharpa_v2/right_kp.xml'
    assert digest(direct.hand_xml)==base['hand']
    plan=direct.read(bundle/'protocol.json')
    ds=recorded_path(plan['dataset'])
    assert digest(ds/'packed.json')==plan['packed_sha256'] and digest(bundle/'paired.npz')==protocol['plan_sha256']
    ranked.root=root;ranked.lockdir=root/'locks';direct.chunks=root/'scenes'
    ranked.rows=np.load(bundle/'paired.npz')['row'];ranked.obs=np.load(ds/'observation_index.npy',mmap_mode='r')[ranked.rows]
    direct.groups=ranked.GROUPS;direct.identity=digest(root/'replay_protocol.json')
    direct.spec_order=direct.read(ds/'hand/hand_spec.json')['joint_order']
    direct.scenes=direct.read(bundle/'scenes.json')
    direct.backend=direct.load_backend(bench);direct.cfg=direct.load_config(bench)
    done={int(f.stem) for f in direct.chunks.glob('*.npz')}
    jobs=np.array(sorted(set(range(len(ranked.rows)))-done))
    queue=deque((int(i),False) for i in np.random.default_rng(a.seed).permutation(jobs))
    children={};complete=0
    while queue or children:
        while queue and len(children)<a.workers:
            i,expanded=queue.popleft()
            if (direct.chunks/f'{i:05d}.npz').exists():continue
            pid=os.fork()
            if pid==0:
                try:ranked.run_one(i,expanded,wait_for_lock=False,force_threads=protocol['force_threads'])
                except BaseException:
                    traceback.print_exc();os._exit(1)
                os._exit(0)
            children[pid]=(i,expanded)
        if not children:break
        pid,status=os.wait();i,expanded=children.pop(pid)
        if status:
            if os.waitstatus_to_exitcode(status)==-11 and not expanded:
                queue.appendleft((i,True));continue
            print('assistant worker exception',i,os.waitstatus_to_exitcode(status),flush=True)
        elif (direct.chunks/f'{i:05d}.npz').exists():
            complete+=1
            if complete%100==0:print('completed or verified',complete,flush=True)


if __name__=='__main__':
    main()
