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

from .timing import record
from .config import load_config, sha256
from .records import atomic_json, encode, scene_key, scene_path
from .recovery import SceneInputError


def quarantine_path(root, scene):
    return root / 'quarantine' / (scene_key(scene) + '.json')


def accounted_for(root, scene):
    return scene_path(root, scene).is_file() or quarantine_path(root, scene).is_file()


def lock(path, nonblocking=False):
    stream = open(path, 'a+')
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | (fcntl.LOCK_NB if nonblocking else 0))
    except BaseException:
        stream.close()
        raise
    return stream


def package_identity():
    from DexGrasp.data.generation.provenance import runtime_hashes
    return hashlib.sha256(encode(runtime_hashes(Path(__file__).resolve().parents[4], worker='floating_worker.py'))).hexdigest()


def process_scenes(config, scenes, recipe, root, identity, owner, initializer_factory=None):
    from .init.model_guided import ModelGuidedInit
    from .worker import produce
    source = config.get('evaluation_source')
    with ExitStack() as lifetime:
        initializer = None
        for scene in scenes:
            if (root/'alarm.json').exists():
                raise RuntimeError('Production alarm requires review')
            if accounted_for(root, scene):
                continue
            key = scene_key(scene)
            try:
                claim = lock(root/'claims'/key, True)
            except BlockingIOError:
                continue
            with claim, record(root, config.get('execution', {}).get('stage_timings', False)):
                if accounted_for(root, scene):
                    continue
                if not source and initializer is None:
                    if initializer_factory is None:
                        initializer = ModelGuidedInit(config)
                        lifetime.callback(initializer.close)
                    else:
                        initializer = initializer_factory(config)
                current = root/'active'/(owner['gpu_uuid']+'.json')
                atomic_json(current, dict(scene=scene, run_identity=identity, owner=owner))
                try:
                    produce(config, scene, recipe, initializer, root, identity, owner, Path(source) if source else None)
                except RuntimeError as error:
                    fatal = ('cuda_error_illegal_address', 'an illegal memory access',
                             'cuda_error_launch_failed', 'device-side assert triggered')
                    if any(term in str(error).lower() for term in fatal):
                        atomic_json(current, dict(scene=scene, run_identity=identity, owner=owner,
                                                  context_failure=str(error)))
                    raise
                except SceneInputError as error:
                    quarantine(root, scene, identity, owner, 'scene_input', str(error))
                current.unlink(missing_ok=True)


def quarantine(root, scene, identity, owner, stage, reason):
    atomic_json(quarantine_path(root, scene), dict(schema='floating-scene-quarantine/v1',
        run_identity=identity, scene_id=scene_key(scene), scene=scene, worker=owner,
        stage=stage, reason=reason, attempts_due=200))


def committed(root, scene, identity):
    from .records import read_scene
    marker = quarantine_path(root, scene)
    path = scene_path(root, scene)
    key = scene_key(scene)
    if marker.exists():
        value = json.loads(marker.read_text())
        if (path.exists() or value['run_identity'] != identity or value['scene_id'] != key
                or value['schema'] != 'floating-scene-quarantine/v1' or value['attempts_due'] != 200):
            raise ValueError(f'Conflicting quarantine record {marker}')
        return dict(scene_id=key, path=str(marker.relative_to(root)), sha256=sha256(marker), quarantined=True)
    row = read_scene(root, scene)
    if row['run_identity'] != identity or row['scene_id'] != key or len(row['candidates']) != 200:
        raise ValueError(f'Incomplete or foreign scene {path}')
    result = dict(scene_id=key, path=str(path.relative_to(root)), sha256=sha256(path))
    queue = root/'cpu-pending'/(key+'.json.gz')
    if row['cpu_pending']:
        import gzip
        with gzip.open(queue, 'rt') as stream:
            payload = json.load(stream)
        if payload['run_identity'] != identity or len(payload['pending']) != row['cpu_pending']:
            raise ValueError(f'Incomplete recovery queue {queue}')
        result.update(pending=row['cpu_pending'], queue=str(queue.relative_to(root)), queue_sha256=sha256(queue))
    return result


def generate(path, output=None, objects=None, evaluation_source=None):
    cfg, scenes, recipe = load_config(path, objects)
    return generate_resolved(cfg, scenes, recipe, output or cfg['output']['directory'], evaluation_source)


def generate_resolved(cfg, scenes, recipe, output, evaluation_source=None, *, scene_launcher=None):
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    (root/'claims').mkdir(exist_ok=True)
    source_index = None
    if evaluation_source:
        source = Path(evaluation_source).resolve(strict=True)
        if source == root:
            raise ValueError('Evaluation needs its own output directory')
        source_manifest = json.loads((source/'manifest.json').read_text())
        marker = next((source/name for name in ('complete.json','partial.json') if (source/name).exists()), None)
        if marker is None:
            raise ValueError('Evaluation requires a published source run')
        publication = json.loads(marker.read_text())
        if publication['identity'] != source_manifest['identity']:
            raise ValueError('Source run identity mismatch')
        entries = {entry['scene_id']: entry for entry in publication['artifacts']}
        for scene in scenes:
            entry = committed(source, scene, publication['identity'])
            if entry != entries.get(scene_key(scene)) or entry.get('quarantined'):
                raise ValueError('Unverified or unavailable input scene')
        cfg['evaluation_source'] = str(source)
        source_index = sha256(marker)
    semantic = {k:v for k,v in cfg.items() if k not in ('execution','output','status')}
    checkout = Path(__file__).resolve().parents[4]
    git_sha = subprocess.check_output(['git','-C',str(checkout),'rev-parse','HEAD'],text=True).strip()
    schema = 'tabletop-generation/v1' if cfg['task'].get('environment')=='tabletop' else 'floating-generation/v2'
    manifest = dict(git_sha=git_sha, schema=schema, config=semantic, scenes=scenes,
                    source_publication=source_index, implementation=package_identity())
    identity = hashlib.sha256(encode(manifest)).hexdigest()
    manifest['identity'] = identity
    with lock(root/'run.lock', True) as run_lock:
        path = root/'manifest.json'
        if path.exists() and json.loads(path.read_text()) != manifest:
            raise ValueError('Run identity differs from existing manifest')
        if not path.exists():
            atomic_json(path, manifest)
        if (root/'alarm.json').exists():
            raise RuntimeError(f'Production stopped; inspect {root}/alarm.json')
        sealed = next((root/name for name in ('complete.json','partial.json') if (root/name).exists()), None)
        if sealed is None and not all(accounted_for(root, s) for s in scenes):
            launch = scene_launcher or launch_workers
            launch(cfg, scenes, recipe, root, identity, run_lock.fileno())
        entries = [committed(root, scene, identity) for scene in scenes]
        index = dict(identity=identity, artifacts=entries)
        if sealed and json.loads(sealed.read_text()) != index:
            raise ValueError('Published checksums differ')
        status = 'partial' if any(e.get('quarantined') or e.get('pending') for e in entries) else 'complete'
        if sealed is None:
            atomic_json(root/(status+'.json'), index)
        return dict(status=status, scenes=len(scenes), quarantined=sum(bool(e.get('quarantined')) for e in entries),
                    cpu_pending=sum(e.get('pending', 0) for e in entries), output=str(root), resumed=bool(sealed))


def guard_commands(cfg, root, request_data):
    source = Path(__file__).resolve().parents[4]
    execution = cfg['execution']
    devices = execution['devices']
    available = sorted(os.sched_getaffinity(0))
    quota = Path('/sys/fs/cgroup/cpu.max')
    if quota.exists():
        amount, period = quota.read_text().split()
        if amount != 'max':
            available = available[:max(1,int(amount)//int(period))]
    if 'worker_cpus' in execution:
        available = [cpu for cpu in execution['worker_cpus'] if cpu in available]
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
    atomic_json(request, request_data)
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
                    host_memory_policy=execution.get('host_memory_policy', 'clean_inactive_file_v2'),
                    cache_aware_memory=True, archive_runtime=False))
        commands.append([sys.executable, '-m', 'DexGrasp.data.generation.jobs.run', str(spec),'--name',invocation+'-'+gpu_uuid])
    return runtime, commands


def launch_workers(cfg, scenes, recipe, root, identity, run_fd):
    request = dict(config=cfg, scenes=scenes, recipe=recipe, root=str(root), identity=identity)
    runtime, commands = guard_commands(cfg, root, request)

    def supervise(cmd):
        spec = json.loads(Path(cmd[3]).read_text())
        gpu = spec['gpu_uuid']
        for attempt in range(2 * len(scenes) + 2):
            if (root/'alarm.json').exists():
                return
            name = cmd[-1] + '-' + str(attempt)
            result = subprocess.run([*cmd[:-1], name], pass_fds=(run_fd,),
                                    env=dict(os.environ, DEXGRASP_RUN_LOCK_FD=str(run_fd)))
            if result.returncode == 0:
                return
            attempt_dir = runtime/'runs'/name
            receipt = attempt_dir/'result.json'
            active = root/'active'/(gpu+'.json')
            failure = json.loads(receipt.read_text()) if receipt.exists() else {}
            reason = failure.get('stop_reason')
            process = attempt_dir/'pid-identity.json'
            lease = json.loads(active.read_text()) if active.exists() else {}
            owned = (process.exists() and lease.get('run_identity') == identity
                     and lease.get('owner', {}).get('guard_receipt') == str(process))
            if owned and (lease.get('context_failure') or reason in ('no_progress_timeout','runtime_safety_error') or
                          reason is None and failure.get('exit_code') in (-9,-11,-6)):
                scene = lease['scene']
                key = scene_key(scene)
                with lock(root/'claims'/key):
                    if not accounted_for(root, scene):
                        history = root/'interruptions'/(key+'.json')
                        events = json.loads(history.read_text()) if history.exists() else []
                        events.append(dict(attempt=str(attempt_dir), failure=failure))
                        atomic_json(history, events)
                        if len(events) >= 2:
                            # A repeated hard exit on another scene can indicate a sick GPU.
                            previous = root/'device-failures'/(gpu+'-repeated-exit.json')
                            if previous.exists() and json.loads(previous.read_text())['scene_id'] != key:
                                fault = dict(gpu=gpu, scene_id=key, reason='repeated_worker_exit_across_scenes',
                                             attempt=str(attempt_dir))
                                atomic_json(root/'device-failures'/(gpu+'.json'), fault)
                                return fault
                            atomic_json(previous, dict(scene_id=key, attempt=str(attempt_dir)))
                            quarantine(root, scene, identity, lease['owner'], 'worker_exit', events)
                continue
            fault = dict(gpu=gpu, attempt=str(attempt_dir), failure=failure)
            atomic_json(root/'device-failures'/(gpu+'.json'), fault)
            return fault
        return dict(gpu=gpu, reason='worker restart budget exhausted')
    with ThreadPoolExecutor(max_workers=len(commands)) as executor:
        remaining = commands
        failures = []
        while remaining:
            futures = {executor.submit(supervise, cmd): cmd for cmd in remaining}
            remaining = []
            for future in as_completed(futures):
                fault = future.result()
                if fault:
                    failures.append(fault)
                else:
                    remaining.append(futures[future])
            if all(accounted_for(root, scene) for scene in scenes):
                return
            if not remaining or len(remaining) == len(futures):
                atomic_json(root/'alarm.json', dict(reason='pending_scenes_without_progress', failures=failures))
                raise RuntimeError(f'Production stalled; inspect {root}/alarm.json')
            # A healthy peer may have skipped the final claim of a now-retired GPU.
            # Give surviving devices one sweep over those released claims.
            remaining = [[*cmd[:-1], cmd[-1]+'-sweep'] for cmd in remaining]
