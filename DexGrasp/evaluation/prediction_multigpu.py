"""Scene-balanced prediction replay on one allocated node (four GPUs by default).

plan is CPU-only; run binds actual GPU UUIDs and invokes the existing guarded
runner once per shard. No distributed training runtime or inter-GPU collectives.
"""
from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from .prediction_eval import load_request

SOURCE = Path(__file__).resolve().parents[2]
RUNNER = 'DexGrasp.data.generation.jobs.run'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.partial')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def sources():
    from DexGrasp.data.generation.provenance import runtime_hashes
    return runtime_hashes(SOURCE, worker='prediction_worker.py')


def partition(candidates, ranks):
    """LPT scene assignment: fixed candidates, no resampling or filtering.

    Estimate per-candidate work as 500*6 force steps plus 25 per supplied
    control waypoint and the fixed lift. All candidates of a scene share a rank.
    """
    if ranks < 1: raise ValueError('positive rank count required')
    groups = {}
    for i, row in enumerate(candidates):
        groups.setdefault(row['scene'], []).append(i)
    def cost(indices):
        total = 0
        for i in indices:
            row = candidates[i]
            if row.get('invalid_reason'): total += 1; continue
            total += 3250 + 25 * sum(len(row[s]) if isinstance(row[s],list) else 1
                                    for s in ('pregrasp','grasp','squeeze'))
        return total
    ordered = sorted(groups.items(), key=lambda item: (-cost(item[1]), item[0]))
    shards = [[] for _ in range(ranks)]; loads = [0]*ranks
    for scene, indices in ordered:
        rank = min(range(ranks),key=lambda r:(loads[r],r))
        shards[rank].extend(indices); loads[rank] += cost(indices)
    for shard in shards: shard.sort()
    return shards, loads


def plan(request_path, destination, *, ranks=4, batch_size=64, scene_batch_size=8,
         candidate_chunk_size=1024):
    destination=Path(destination).resolve()
    if destination.exists(): raise FileExistsError(destination)
    request=load_request(request_path)
    if request['protocol']!='tabletop':raise ValueError('four-GPU prediction pipeline currently requires tabletop')
    if min(ranks,batch_size,scene_batch_size,candidate_chunk_size)<1:raise ValueError('positive sizes required')
    shards,loads=partition(request['candidates'],ranks)
    destination.mkdir(parents=True)
    settings=dict(eval_batch=batch_size,prediction_scene_batch=scene_batch_size,
                  prediction_chunk_size=candidate_chunk_size)
    assignments=[]
    for rank,indices in enumerate(shards):
        subset=dict(request,candidates=[request['candidates'][i] for i in indices])
        path=destination/f'rank-{rank:03d}'/'request.json'
        write(path,subset)
        assignments.append(dict(rank=rank,request=str(path),request_sha256=sha(path),
                                candidate_indices=indices,candidates=len(indices),estimated_work=loads[rank]))
    manifest=dict(schema='dexgrasp-prediction-multigpu/v1',world_size=ranks,
        source_request=str(Path(request_path).resolve()),source_request_sha256=sha(request_path),
        decoded_sha256=request['decoded_sha256'],control_source=request['control_source'],
        candidates=len(request['candidates']),source_identity=sources(),settings=settings,assignments=assignments)
    write(destination/'manifest.json',manifest)
    return manifest


def check(destination):
    destination=Path(destination).resolve()
    manifest=json.loads((destination/'manifest.json').read_text())
    if manifest.get('schema')!='dexgrasp-prediction-multigpu/v1':raise ValueError('unsupported manifest')
    if manifest['source_identity']!=sources():raise ValueError('source changed; prepare a new plan')
    if sha(manifest['source_request'])!=manifest['source_request_sha256']:raise ValueError('source request changed')
    request=load_request(manifest['source_request'])
    shards,_=partition(request['candidates'],manifest['world_size'])
    if len(manifest['assignments'])!=manifest['world_size']:raise ValueError('rank count changed')
    seen=[]
    for rank,item in enumerate(manifest['assignments']):
        if item['rank']!=rank or item['candidate_indices']!=shards[rank]:raise ValueError('partition changed')
        path=destination/f'rank-{rank:03d}'/'request.json'
        if str(path)!=item['request'] or sha(path)!=item['request_sha256']:raise ValueError('shard changed')
        subset=json.loads(path.read_text())
        if subset!=dict(request,candidates=[request['candidates'][i] for i in shards[rank]]):
            raise ValueError('shard does not preserve source candidates')
        seen.extend(shards[rank])
    if sorted(seen)!=list(range(len(request['candidates']))):raise ValueError('incomplete or duplicate partition')
    return manifest,request


def allocated_gpus(count):
    lines=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True,timeout=15)
    rows=[tuple(p.strip() for p in line.split(',')) for line in lines.splitlines() if line.strip()]
    visible=os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible is not None:
        wanted=visible.split(',');rows=[r for r in rows if r[0] in wanted or r[1] in wanted]
    ids=[r[1] for r in rows]
    if len(ids)!=count or len(set(ids))!=count or any(not x.startswith('GPU-') for x in ids):
        raise ValueError(f'expected exactly {count} allocated GPUs, found {len(ids)}')
    return ids


def merge(manifest, request, reports):
    """Join by identity; an absent rank stays missing in the original denominator."""
    rows=[dict(sample_index=r['sample_index'],candidate_index=r['candidate_index'],
               status='simulation_error',physical_success=None,collision_free=None,
               reason='rank_result_missing') for r in request['candidates']]
    versions=None
    source_hashes=manifest['source_identity']
    for item in manifest['assignments']:
        rank=item['rank'];report=reports.get(rank)
        if report is None:continue
        if (report.get('schema')!='dexgrasp-physics-result/v1' or report.get('protocol')!='tabletop-noslip0/v3'
                or report.get('backend')!='warp' or report.get('decoded_sha256')!=manifest['decoded_sha256']
                or report.get('request_sha256')!=item['request_sha256']):
            raise ValueError('rank report identity mismatch')
        if report.get('runtime_sources')!=source_hashes:raise ValueError('rank source identity mismatch')
        if versions is not None and report.get('versions')!=versions:raise ValueError('rank runtime versions differ')
        versions=report.get('versions')
        expected={(request['candidates'][i]['sample_index'],request['candidates'][i]['candidate_index']):i
                  for i in item['candidate_indices']}
        seen=set()
        for row in report['results']:
            key=row['sample_index'],row['candidate_index']
            if key not in expected or key in seen:raise ValueError('unknown or duplicate candidate result')
            truth={'success':True,'failure':False,'invalid_input':None,'simulation_error':None}
            if row['status'] not in truth or row['physical_success'] is not truth[row['status']]:
                raise ValueError('inconsistent physical result')
            rows[expected[key]]=row;seen.add(key)
        if seen!=set(expected):raise ValueError('incomplete rank result')
    counts=Counter(row['status'] for row in rows)
    measured=counts['success']+counts['failure'];n=len(rows)
    return dict(schema='dexgrasp-physics-result/v1',protocol='tabletop-noslip0/v3',backend='warp',
        decoded_sha256=manifest['decoded_sha256'],control_source=manifest['control_source'],
        request_sha256=manifest['source_request_sha256'],results=rows,candidates=n,
        **({'selection_sha256': request['selection_sha256']} if 'selection_sha256' in request else {}),
        runtime_sources=source_hashes,
        counts={s:counts[s] for s in ('success','failure','invalid_input','simulation_error')},
        successful_candidates=counts['success'],candidate_denominator=n,missing_physics=n-measured,
        physics_coverage=measured/n,physical_success_rate=counts['success']/n if measured==n else None,
        world_size=manifest['world_size'],versions=versions,
        rank_summaries={str(rank):{k:r.get(k) for k in ('elapsed_s','timing','runtime','counts','candidates_per_s')}
                        for rank,r in reports.items()})


def stop_owned(children):
    """Signal only this invocation's workers after validating recorded start ticks."""
    for child,attempt,log in children:
        path=attempt/'process.json'
        if not path.exists():continue
        try:
            info=json.loads(path.read_text())
            fields=Path(f"/proc/{info['pid']}/stat").read_text().split(')')[-1].split()
            if fields[19]==str(info['start_ticks']) and int(fields[2])==info['pgid']==info['pid']:
                os.killpg(info['pgid'],signal.SIGTERM)
        except (OSError, ValueError, KeyError):pass


def run(destination, *, name, hours=2., resume=False):
    destination=Path(destination).resolve()
    manifest,request=check(destination)
    if hours<=0 or not name or Path(name).name!=name or name in ('.','..'):raise ValueError('valid run name and positive hours required')
    uuids=allocated_gpus(manifest['world_size'])
    owner=(destination/'owner.lock').open('a')
    fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not resume and any(destination.glob('rank-*/runs/*')):raise ValueError('existing attempts require --resume')
    cpus=sorted(os.sched_getaffinity(0))
    quota=Path('/sys/fs/cgroup/cpu.max')
    fields=quota.read_text().split() if quota.exists() else ['max']
    if fields[0]!='max':cpus=cpus[:max(1,int(fields[0])//int(fields[1]))]
    if len(cpus)<len(uuids):raise ValueError('at least one allocated CPU per rank required')
    if any((destination/f'rank-{i:03d}'/'runs'/name).exists() for i in range(len(uuids))):
        raise ValueError('attempt name already exists')
    invocation=destination/'invocations'/name;invocation.mkdir(parents=True,exist_ok=False)
    children=[];received=[];old={sig:signal.getsignal(sig) for sig in (signal.SIGINT,signal.SIGTERM)}
    for sig in old:signal.signal(sig,lambda number,frame:received.append(number))
    started=time.perf_counter()
    try:
        for item,uuid in zip(manifest['assignments'],uuids):
            if not item['candidates']:continue
            rank=item['rank'];root=destination/f'rank-{rank:03d}'
            suffix=uuid.removeprefix('GPU-')
            locks=[root/'rank.lock',Path(f'/tmp/dexonomy-gpu-{suffix}.lock'),
                   Path(f'/tmp/dexgrasp-simulation-gpu-{suffix}.lock')]
            for lock in locks:lock.touch(exist_ok=True)
            config=dict(manifest['settings'],source=str(SOURCE),python=sys.executable,
                output_root=str(root),worker='prediction_worker.py',prediction_request=item['request'],
                prediction_checkpoint_dir=str(root/'chunks'),gpu_uuid=uuid,cpu_ids=cpus[rank::len(uuids)],
                locks=list(map(str,locks)),case_limit_s=max(1,int(hours*3600)),execution_mode='sequential',
                capture_qp=False,data_reuse=True,rank=rank,world_size=len(uuids))
            path=invocation/f'rank-{rank:03d}.json';write(path,config)
            log=(invocation/f'rank-{rank:03d}.log').open('w')
            child=subprocess.Popen([sys.executable,'-B','-m',RUNNER,str(path),'--name',name],
                                   stdout=log,stderr=subprocess.STDOUT,start_new_session=True, cwd=SOURCE)
            children.append((child,root/'runs'/name,log))
        while any(child.poll() is None for child,_,_ in children):
            if received:stop_owned(children)
            time.sleep(1)
        codes=[child.wait() for child,_,_ in children]
        reports={}
        for item in manifest['assignments']:
            path=destination/f"rank-{item['rank']:03d}"/'runs'/name/'data/physics.json'
            if path.exists():reports[item['rank']]=json.loads(path.read_text())
        result=merge(manifest,request,reports)
        result.update(elapsed_s=time.perf_counter()-started,exit_codes=codes)
        result['candidates_per_s']=result['candidates']/result['elapsed_s']
        write(invocation/'physics.json',result)
        write(destination/'latest.json',dict(result=str(invocation/'physics.json'),counts=result['counts'],
                                            missing_physics=result['missing_physics'],elapsed_s=result['elapsed_s']))
        return 0 if all(code==0 for code in codes) and not result['missing_physics'] else 2
    finally:
        if any(child.poll() is None for child,_,_ in children):
            stop_owned(children)
            for child,_,_ in children:child.wait(timeout=30)
        for _,_,log in children:log.close()
        for sig,handler in old.items():signal.signal(sig,handler)
        owner.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('plan');p.add_argument('request');p.add_argument('--output',required=True)
    p.add_argument('--gpus',type=int,default=4);p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--scene-batch-size',type=int,default=8);p.add_argument('--candidate-chunk-size',type=int,default=1024)
    p=sub.add_parser('check');p.add_argument('destination')
    p=sub.add_parser('run');p.add_argument('destination');p.add_argument('--name',required=True)
    p.add_argument('--hours',type=float,default=2);p.add_argument('--resume',action='store_true')
    p.add_argument('--trusted-scenes',action='store_true',help='Authorize local pickle-backed scene assets')
    args=parser.parse_args()
    if args.command=='plan':
        m=plan(args.request,args.output,ranks=args.gpus,batch_size=args.batch_size,
               scene_batch_size=args.scene_batch_size,candidate_chunk_size=args.candidate_chunk_size)
        print(json.dumps(dict(world_size=m['world_size'],candidates=m['candidates'],
                             rank_candidates=[a['candidates'] for a in m['assignments']],physics='NOT_RUN')))
    elif args.command=='check':
        m,_=check(args.destination);print(json.dumps(dict(valid=True,world_size=m['world_size'],candidates=m['candidates'])))
    else:
        if not args.trusted_scenes:
            parser.error('run requires --trusted-scenes for local pickle-backed scene assets')
        raise SystemExit(run(args.destination,name=args.name,hours=args.hours,resume=args.resume))


if __name__=='__main__':main()
