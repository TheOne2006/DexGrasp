"""Claim complete scenes, publish atomic records, and supervise one worker per GPU."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

from .config import load_config, sha256
from .records import atomic_json, encode, scene_key, scene_path


def lock(path, nonblocking=False):
    stream = open(path, 'a+')
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | (fcntl.LOCK_NB if nonblocking else 0))
    except BaseException:
        stream.close()
        raise
    return stream


def package_identity():
    import dexgrasp
    import dexonomy
    digest = hashlib.sha256()
    for module in (dexgrasp, dexonomy):
        base = Path(module.__file__).parent
        for p in sorted(base.rglob('*.py')):
            digest.update(str(p.relative_to(base.parent)).encode() + b'\x00')
            digest.update(hashlib.sha256(p.read_bytes()).digest())
    return digest.hexdigest()


def process_scenes(config, scenes, recipe, root, identity, owner):
    from .capacity import geometry_cost, group_fits
    from .init.model_guided import ModelGuidedInit
    from .worker import generate_group
    execution = config['execution']
    budgets = execution.get('scene_group_limits')
    with ExitStack() as lifetime:
        initializer = None
        queue = iter(scenes)
        pending = next(queue, None)
        while pending is not None:
            with ExitStack() as claims:
                group, costs = [], []
                while pending is not None and len(group) < execution['scenes_per_group']:
                    scene = pending
                    if not scene_path(root, scene).exists():
                        cost = geometry_cost(scene) if budgets else None
                        if group and budgets and not group_fits(costs, cost, budgets):
                            break
                        try:
                            claims.enter_context(lock(root/'claims'/scene_key(scene), True))
                        except BlockingIOError:
                            pass
                        else:
                            if not scene_path(root, scene).exists():
                                group.append(scene)
                                costs.append(cost)
                    pending = next(queue, None)
                if not group:
                    continue
                if initializer is None and config['pipeline']['init']['method'] == 'model_guided':
                    initializer = ModelGuidedInit(config)
                    lifetime.callback(initializer.close)
                rows, summary = generate_group(config, group, recipe, initializer)
                for scene in group:
                    attempts = rows[scene['scene']]
                    if len(attempts) != config['sampling']['directions_per_scene']*config['sampling']['samples_per_direction']:
                        raise ValueError("Incomplete scene")
                    atomic_json(scene_path(root,scene), dict(schema='floating-controls/v1', run_identity=identity,
                        scene_id=scene_key(scene), worker=owner, dataset=scene['dataset'],
                        object_id=scene['object_id'], scale_code=scene['scale_code'],
                        split=scene.get('split'), protocol=config['pipeline']['eval']['protocol'],
                        group_summary=summary, candidates=attempts))
                print(json.dumps(summary), flush=True)


def generate(path, output=None, objects=None):
    cfg, scenes, recipe = load_config(path, objects)
    root = Path(output or cfg['output']['directory']).resolve()
    root.mkdir(parents=True, exist_ok=True)
    for name in ('claims','scenes'):
        (root/name).mkdir(exist_ok=True)
    semantic = {k: v for k,v in cfg.items() if k not in ('execution','output','status')}
    checkout = Path(__file__).resolve().parents[3]
    git_sha = subprocess.check_output(['git','-C',str(checkout),'rev-parse','HEAD'],text=True).strip()
    manifest = dict(git_sha=git_sha, schema='floating-generation/v1', config=semantic, scenes=scenes,
                    implementation=package_identity())
    identity = hashlib.sha256(encode(manifest)).hexdigest()
    manifest['identity'] = identity
    with lock(root/'run.lock', True):
        p = root/'manifest.json'
        if p.exists():
            if json.loads(p.read_text()) != manifest:
                raise ValueError("Run identity differs from the existing manifest")
        else:
            atomic_json(p, manifest)
        # A completed publication is immutable. Verify saved checksums on resume.
        if (root/'complete.json').exists():
            complete = json.loads((root/'complete.json').read_text())
            if complete['identity'] != identity or len(complete['artifacts']) != len(scenes):
                raise ValueError("Publication does not match its manifest")
            for item, scene in zip(complete['artifacts'], scenes):
                artifact = scene_path(root,scene)
                if item['path'] != str(artifact.relative_to(root)) or sha256(artifact) != item['sha256']:
                    raise ValueError(f"Committed scene failed integrity check: {artifact}")
            return dict(status='complete', scenes=len(scenes), output=str(root), resumed=True)
        if not all(scene_path(root,s).is_file() for s in scenes):
            launch_workers(cfg, scenes, recipe, root, identity)
        index = []
        for scene in scenes:
            artifact = scene_path(root,scene)
            if not artifact.is_file():
                raise RuntimeError(f"Missing committed scene {artifact}")
            from .records import read_scene
            record = read_scene(root,scene)
            if record['run_identity'] != identity or len(record['candidates']) != (
                    cfg['sampling']['directions_per_scene']*cfg['sampling']['samples_per_direction']):
                raise ValueError(f"Incomplete or foreign scene: {artifact}")
            index.append(dict(path=str(artifact.relative_to(root)),bytes=artifact.stat().st_size,sha256=sha256(artifact)))
        atomic_json(root/'complete.json', dict(identity=identity, artifacts=index))
    return dict(status='complete', scenes=len(scenes), output=str(root))


def launch_workers(cfg, scenes, recipe, root, identity):
    import dexonomy
    source = Path(dexonomy.__file__).resolve().parent.parent
    guard = source/'scripts/grouped_production/run.py'
    execution = cfg['execution']
    devices = execution['devices']
    available = sorted(os.sched_getaffinity(0))
    quota = Path('/sys/fs/cgroup/cpu.max')
    if quota.exists():
        amount, period = quota.read_text().split()
        if amount != 'max':
            available = available[:max(1,int(amount)//int(period))]
    if len(available) < len(devices):
        raise RuntimeError("Fewer allocated CPU cores than GPU workers")
    cores = min(execution['cpu_threads_per_worker'], len(available)//len(devices))
    config_ik_workers = execution.get('ik_processes_per_worker', 1)
    if config_ik_workers > cores:
        raise ValueError(f'IK requests {config_ik_workers} processes per GPU but only {cores} CPUs are allocated')
    runtime = Path(execution.get('guard_directory', root/'.execution'))
    runtime.mkdir(parents=True, exist_ok=True)
    invocation = uuid.uuid4().hex
    # All guard processes read one immutable request. Keep it separate from final artifacts.
    request = runtime/(invocation+'.json')
    atomic_json(request, dict(config=cfg, scenes=scenes, recipe=recipe, root=str(root), identity=identity))
    request_sha = sha256(request)
    commands = []
    for rank, gpu in enumerate(devices):
        gpu_uuid = subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=uuid',
                                            '--format=csv,noheader'],text=True).strip()
        slot = runtime/gpu_uuid
        slot.mkdir(exist_ok=True)
        private_locks = [slot/'guard.lock', slot/'execution.lock']
        for item in private_locks:
            item.touch(exist_ok=True)
        shared = Path(execution['gpu_lock_dir'])/(gpu_uuid+'.lock')
        if not shared.is_file():
            raise ValueError(f"Missing coordination lock {shared}")
        spec = slot/(invocation+'.json')
        atomic_json(spec, dict(source=str(source), python=sys.executable, gpu_uuid=gpu_uuid,
                    output_root=str(runtime), locks=list(map(str,[shared,*private_locks])),
                    generation_request=str(request), generation_request_sha256=request_sha, cpu_ids=available[rank*cores:(rank+1)*cores],
                    blas_threads=cores, worker='floating_worker.py', capture_qp=False,
                    cache_aware_memory=True, archive_runtime=False))
        commands.append([sys.executable, str(guard), str(spec),'--name',invocation+'-'+gpu_uuid])
    with ThreadPoolExecutor(max_workers=len(commands)) as executor:
        futures = {executor.submit(subprocess.run, cmd):cmd for cmd in commands}
        failed = []
        for future in as_completed(futures):
            if future.result().returncode:
                cmd = futures[future]
                failed.append(cmd[2])
                print(f"Guard exited with a failure: {cmd[2]}", file=sys.stderr, flush=True)
        if failed:
            raise RuntimeError(f"Guarded worker failed. See {runtime}/runs/{invocation}-*/")
