"""Explicit prediction -> physical evaluation boundary; imports stay lightweight."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time


def load_request(path):
    import numpy as np
    path = Path(path).resolve()
    request = json.loads(path.read_text())
    if (request['schema'] != 'dexgrasp-physics/v1' or request['frame'] != 'world'
            or request['units'] != {'length': 'm', 'angle': 'rad'}
            or request['protocol'] not in ('floating', 'tabletop')
            or request.get('hand_pose_frame') != 'official_hand_root'):
        raise ValueError('unsupported schema/frame/units/protocol')
    if not request.get('control_source'):
        raise ValueError('control construction provenance required')
    names = request['joint_names']
    if len(names) != 22 or len(set(names)) != 22 or not all(isinstance(n, str) and n for n in names):
        raise ValueError('22 unique named Sharpa joints required')
    digest = request['decoded_sha256']
    if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
        raise ValueError('decoded_sha256 must be a SHA256')
    request['hand_xml'] = str((path.parent / request['hand_xml']).resolve())
    seen = set()
    if not request['candidates']:
        raise ValueError('empty candidate set')
    for row in request['candidates']:
        key = (row['sample_index'], row['candidate_index'])
        if any(type(k) is not int or k < 0 for k in key) or key in seen:
            raise ValueError('invalid or duplicate candidate identity')
        seen.add(key)
        row['scene'] = str((path.parent / row['scene']).resolve())
        if row.get('invalid_reason'):
            continue
        for stage in ('pregrasp', 'grasp', 'squeeze'):
            poses = row[stage] if isinstance(row[stage], list) else [row[stage]]
            if not poses:
                raise ValueError('empty control trajectory')
            for pose in poses:
                R, t, q = (np.asarray(pose[k], dtype=float) for k in ('R', 't', 'q'))
                if R.shape != (3, 3) or t.shape != (3,) or q.shape != (22,):
                    raise ValueError('R/t/q shape must be 3x3/3/22')
                if not all(np.isfinite(x).all() for x in (R, t, q)):
                    raise ValueError('nonfinite pose')
                if not np.allclose(R.T @ R, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(R), 1, atol=1e-5):
                    raise ValueError('R must be a proper rotation')
    return request


def candidate_data(row, names, host):
    import mujoco
    import numpy as np
    # The compiler order is authoritative; object joints are excluded by qpos adr.
    model = host._model
    joints = [j for j in range(model.njnt) if 7 <= model.jnt_qposadr[j] < 29]
    prefix = host._cfg.hand_prefix
    actual = [model.joint(j).name.removeprefix(prefix) for j in joints]
    if len(joints) != 22 or set(actual) != set(names):
        raise ValueError('hand model and supplied joint names differ')
    order = [names.index(n) for n in actual]
    result = dict(scene_path=row['scene'], pipeline_stage='stability_candidate')
    for stage in ('pregrasp', 'grasp', 'squeeze'):
        poses = row[stage] if isinstance(row[stage], list) else [row[stage]]
        trajectory = []
        for p in poses:
            q = np.asarray(p['q'], float)[order]
            for j, value in zip(joints, q):
                if stage == 'grasp' and model.jnt_limited[j] and not model.jnt_range[j, 0] <= value <= model.jnt_range[j, 1]:
                    raise ValueError(f'{stage}: joint outside model limits')
            quat = np.empty(4)
            mujoco.mju_mat2Quat(quat, np.asarray(p['R'], float).reshape(9))
            trajectory.append(np.concatenate([p['t'], quat, q]))
        result[stage+'_qpos'] = np.stack(trajectory)
    return result


def floating_cpu(host, scene, data):
    """Fork six independent holds from the complete post-squeeze MuJoCo state."""
    import mujoco
    import numpy as np
    from DexGrasp.envs.dexonomy.stages.eval_force_closure_warp import FORCE_DIRECTIONS, _candidate_trajectory, _interpolate_segment
    from DexGrasp.envs.dexonomy.util.np_util import np_get_delta_pose
    # A cached host can still contain the preceding candidate's final object pose.
    host.reset_qpos(data["pregrasp_qpos"][0])
    controls, types, target = _candidate_trajectory(host, scene, data, False)
    directions = []
    def step(n):
        for _ in range(n):
            mujoco.mj_step(host._model, host._data)
            if not np.isfinite(host._data.qpos).all() or not np.isfinite(host._data.qvel).all() or host._data.warning.number.any():
                raise RuntimeError('MuJoCo nonfinite state or warning')
    host.reset_qpos(controls[0])
    for i, (a, b) in enumerate(zip(controls[:-1], controls[1:])):
        for q in _interpolate_segment(a, b, types[i], 5):
            host.set_ctrl(q, types[i])
            step(5)
    terminal = mujoco.MjData(host._model)
    mujoco.mj_copyData(terminal, host._model, host._data)
    for direction in FORCE_DIRECTIONS:
        mujoco.mj_copyData(host._data, host._model, terminal)
        checks = []
        # Match the fixed GPU force-update cadence: one update per five steps.
        for _ in range(10):
            for _ in range(10):
                host.set_active_obj_ext_fdir(direction); step(5)
            trans, rot = np_get_delta_pose(target, host.get_active_obj_pose())
            checks.append(dict(translation_m=float(trans), rotation_deg=float(rot), passes=bool(trans < .05 and rot < 15)))
        directions.append(dict(direction=direction.tolist(), passes=all(c['passes'] for c in checks), pose_checks=checks))
    return dict(passes=all(d['passes'] for d in directions), direction_results=directions)


def evaluate_three_pose_predictions(request, cfg, protocol, world_limit):
    """Replay explicitly decoded model endpoints through the production evaluator."""
    from DexGrasp.envs.dexonomy.stages.eval_force_closure_warp_mixed import MixedForceClosureBatcher
    from DexGrasp.envs.dexonomy.stages.three_pose_eval import evaluate_endpoints
    import numpy as np
    if request['protocol'] != 'floating':
        raise ValueError("Three-pose floating evaluation requires floating scenes")
    if Path(cfg.hand.xml_path).resolve() != Path(request['hand_xml']).resolve():
        raise ValueError("Model and replay hand differ")
    hosts = MixedForceClosureBatcher(cfg, world_limit)
    inputs, results = [], {}
    for row in request['candidates']:
        key = f"{row['sample_index']}/{row['candidate_index']}"
        if row.get('invalid_reason'):
            results[key] = dict(status='INVALID', reason=row['invalid_reason'])
            continue
        path = row['scene']
        if path not in hosts.environments:
            hosts._make_scene_environment(path)
        native = candidate_data(row, request['joint_names'], hosts.environments[path][1])
        targets = [native[s+'_qpos'] for s in ('pregrasp','grasp','squeeze')]
        if any(q.shape != (1,29) for q in targets):
            raise ValueError("Expected exactly one pose per endpoint")
        inputs.append((key,path,np.concatenate(targets)))
    rows, work = evaluate_endpoints(inputs, cfg, protocol, world_limit)
    results.update(rows)
    return dict(protocol=protocol, control='model_eval_three_endpoints_v1', results=results,
                launched_eval_world_steps=work)


def _cpu_worker_init():
    # Each replay process owns a CPU slot. Tiny joint transforms need one BLAS thread.
    import os
    for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'BLIS_NUM_THREADS'):
        os.environ[variable] = '1'


def _replay_host(protocol, scene_path, hand_xml):
    from DexGrasp.envs.dexonomy.stages.eval_force_closure_warp import _make_environment, _prepare_scene
    from DexGrasp.envs.tabletop.protocol import make_host, model_identity

    if protocol == 'tabletop':
        host = make_host(scene_path, hand_xml)
        identity = host.tabletop_identity
        return host, host.tabletop_scene, identity['model_sha256'], identity['scene_sha256']
    scene = _prepare_scene(scene_path, .1)
    host = _make_environment(scene, hand_xml, (.6, .02), False, 0, 'native')
    host._model.opt.tolerance = 1e-8
    host._model.opt.noslip_tolerance = 1e-6
    return host, scene, model_identity(host._model), hashlib.sha256(Path(scene_path).read_bytes()).hexdigest()


def _evaluate_group(job):
    """Each job owns one scene and its mutable simulation state."""
    from contextlib import ExitStack
    with ExitStack() as resources:
        return _replay_rows(*job, resources)


def _replay_rows(request, indexed, backend, batch_size, cache_dir, cache_scope, resources):
    from DexGrasp.envs.tabletop.protocol import evaluate as tabletop_evaluate
    rows = []
    host = cache = None
    hits = 0
    for index, row in indexed:
        result = {k: row[k] for k in ('sample_index', 'candidate_index')}
        result.update(physical_success=None, collision_free=None, status='invalid_input')
        if row.get('invalid_reason'):
            result['reason'] = row['invalid_reason']; rows.append(result); continue
        try:
            scene_path = row['scene']
            if host is None:
                host, scene, model_sha, scene_sha = _replay_host(request['protocol'], scene_path, request['hand_xml'])
            data = candidate_data(row, request['joint_names'], host)
            result['model_sha256'] = model_sha
            result['scene_sha256'] = scene_sha
        except (ValueError, KeyError, OSError) as exc:
            result['reason'] = str(exc); rows.append(result); continue
        if cache_dir is not None:
            from DexGrasp.evaluation.replay_cache import ReplayCache, fingerprint
            if cache is None:
                cache = ReplayCache(cache_dir, scene_sha)
                resources.callback(cache.close)
            key = fingerprint([cache_scope, model_sha, scene_sha, row,
                               index if request['protocol'] == 'tabletop' else None])
            saved = cache.get(key)
            if saved is not None:
                result.update(saved)
                rows.append(result)
                hits += 1
                continue
        result['status'] = 'simulation_error'
        try:
            if request['protocol'] == 'tabletop':
                report = tabletop_evaluate([{'id': str(index), 'data': data}], [host], [0],
                                           backend=backend, batch_size=batch_size)
                metrics = dict(slide=report['slide'], direction_results=report['directions'], combined=report['combined'])
                passed = report['counts']['joint_pass'] == 1
            elif backend == 'cpu':
                metrics = floating_cpu(host, scene, data); passed = metrics['passes']
            else:
                from omegaconf import OmegaConf
                from DexGrasp.envs.dexonomy.stages.eval_force_closure_warp_mixed import evaluate_force_closure_data_warp_mixed
                cfg = OmegaConf.create(dict(hand=dict(xml_path=request['hand_xml']), obj_mass=.1,
                    physics_profile='native', warp_device='cuda:0', op=dict(miu_coef=[.6,.02],
                    hard=False, noslip_iterations=0, skip_pregrasp=False, trans_thre=.05, rot_thre=15)))
                report = evaluate_force_closure_data_warp_mixed([data], cfg, source_names=[str(index)], world_batch_size=batch_size)
                metrics = report['results'][0]['metrics']; passed = report['results'][0]['success']
            outcome = dict(status='success' if passed else 'failure', physical_success=bool(passed), metrics=metrics)
            result.update(outcome)
        except (ValueError, RuntimeError) as exc:
            result['reason'] = str(exc)
        else:
            if cache is not None:
                cache.put(key, outcome)
        rows.append(result)
    return [i for i, _ in indexed], rows, hits


def evaluate(request, *, backend='cpu', batch_size=None, cpu_workers=None, result_cache=None,
             scene_batch_size=8, candidate_chunk_size=1024, checkpoint_dir=None, capacities=None, progress=None):
    import importlib.metadata
    import math
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    from DexGrasp.data.generation.provenance import runtime_hashes
    from DexGrasp.envs.dexonomy.util.cpu_slots import detect_available_cpu_slots
    from DexGrasp.envs.runtime import check_cpu_runtime, require_mixed_warp
    if batch_size is None:
        batch_size = 64 if backend == 'warp' and request['protocol'] == 'tabletop' else 6
    if backend not in ('cpu', 'warp') or batch_size < 1 or (cpu_workers is not None and cpu_workers < 1):
        raise ValueError('invalid backend, batch size or CPU worker count')
    if backend == 'warp' and (cpu_workers is not None or result_cache is not None):
        raise ValueError('CPU workers and result cache require the CPU backend')
    if backend == 'warp' and request['protocol'] == 'tabletop':
        from .prediction_tabletop import evaluate as evaluate_tabletop
        return evaluate_tabletop(request, backend=backend, batch_size=batch_size,
            scene_batch_size=scene_batch_size, candidate_chunk_size=candidate_chunk_size,
            checkpoint_dir=checkpoint_dir, capacities=capacities, progress=progress)
    if checkpoint_dir is not None:
        raise ValueError('chunk checkpoints require the Tabletop Warp backend')
    check_cpu_runtime()
    if backend == 'warp':
        require_mixed_warp()
    started = time.perf_counter()
    sources = runtime_hashes(Path(__file__).resolve().parents[2], worker="prediction_worker.py")
    versions = {n: importlib.metadata.version(n) for n in
                (('numpy','mujoco','mujoco-warp','warp-lang') if backend == 'warp' else ('numpy','mujoco'))}
    metadata = {k: v for k, v in request.items() if k != 'candidates'}
    groups = {}
    for i, row in enumerate(request['candidates']):
        groups.setdefault(row['scene'], []).append((i, row))
    total = len(request['candidates'])
    workers = 1
    if backend == 'cpu':
        slots = detect_available_cpu_slots()
        workers = min(slots, total, cpu_workers or max(len(groups), math.ceil(total / 8)))
    if not total:
        raise ValueError('empty candidate set')
    # Split long scenes only when they would occupy more than an even share of the work.
    size = math.ceil(total / workers)
    scope = None
    if result_cache is not None:
        from DexGrasp.evaluation.replay_cache import fingerprint
        scope = fingerprint([sources, versions, importlib.metadata.version('scipy'),
                             request['joint_names'], request['protocol'], batch_size])
    jobs = [(metadata, group[start:start+size], backend, batch_size, result_cache, scope)
            for group in groups.values() for start in range(0, len(group), size)]
    workers = min(workers, len(jobs))
    rows = [None] * total
    hits = 0

    def collect(parts):
        nonlocal hits
        for indices, results, reused in parts:
            for i, row in zip(indices, results):
                rows[i] = row
            hits += reused

    if workers == 1:
        collect(map(_evaluate_group, jobs))
    else:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn'),
                                 initializer=_cpu_worker_init) as pool:
            collect(pool.map(_evaluate_group, jobs))
    measured = sum(r['physical_success'] is not None for r in rows)
    return dict(schema='dexgrasp-physics-result/v1', decoded_sha256=request['decoded_sha256'],
                protocol=('tabletop-noslip0/v3' if request['protocol']=='tabletop' else 'floating-noslip0/v1'), backend=backend,
                **({'selection_sha256': request['selection_sha256']} if 'selection_sha256' in request else {}),
                control_source=request['control_source'], results=rows,
                counts={s: sum(r['status'] == s for r in rows) for s in ('success','failure','invalid_input','simulation_error')},
                candidates=len(rows), physics_coverage=measured/len(rows),
                physical_success_rate=sum(r['physical_success'] is True for r in rows)/len(rows) if measured == len(rows) else None,
                elapsed_s=time.perf_counter()-started,
                hand_xml_sha256=hashlib.sha256(Path(request['hand_xml']).read_bytes()).hexdigest(),
                runtime_sources=sources, versions=versions,
                **(dict(cpu_workers=workers, result_cache_hits=hits) if backend == 'cpu' else {}),
                collision_note='Collision-free was not independently measured; null is not true.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('request'); p.add_argument('--output', required=True)
    p.add_argument('--backend', choices=('cpu','warp'), default='cpu')
    p.add_argument('--batch-size', type=int, help='World limit: default 64 for GPU Tabletop, 6 otherwise')
    p.add_argument('--scene-batch-size', type=int, default=8)
    p.add_argument('--candidate-chunk-size', type=int, default=1024)
    p.add_argument('--checkpoint-dir', help='Verified completed Tabletop GPU chunks; errors are retried')
    p.add_argument('--cpu-workers', type=int, help='CPU replay processes (default: auto, bounded by CPU quota)')
    p.add_argument('--result-cache', help='Directory for verified completed CPU candidate replays')
    p.add_argument('--three-pose-config', help='Use the same versioned floating controller and evaluator as generation')
    p.add_argument('--trusted-scenes', action='store_true', help='Authorize reading local pickle-backed Dexonomy scene files')
    p.add_argument('--check-only', action='store_true')
    a = p.parse_args()
    request = load_request(a.request)
    if a.check_only:
        result = dict(valid=True, candidates=len(request['candidates']), physics='NOT_RUN')
    else:
        if not a.trusted_scenes:
            p.error('existing Dexonomy scenes use pickle; pass --trusted-scenes only for trusted local assets')
        if a.three_pose_config:
            if a.backend != 'warp' or a.cpu_workers is not None or a.result_cache is not None or a.checkpoint_dir is not None:
                p.error('Three-pose production replay requires --backend warp')
            from omegaconf import OmegaConf
            from DexGrasp.evaluation.replay_recipe import load_config
            config, _, recipe = load_config(a.three_pose_config)
            result = evaluate_three_pose_predictions(request, OmegaConf.create(recipe['eval_config']),
                config['pipeline']['eval']['protocol'], a.batch_size or 6)
        else:
            result = evaluate(request, backend=a.backend, batch_size=a.batch_size,
                              cpu_workers=a.cpu_workers, result_cache=a.result_cache,
                              scene_batch_size=a.scene_batch_size, candidate_chunk_size=a.candidate_chunk_size,
                              checkpoint_dir=a.checkpoint_dir, progress=lambda row: print(json.dumps(row), flush=True))
    result['request_sha256'] = hashlib.sha256(Path(a.request).read_bytes()).hexdigest()
    import numpy as np
    def serial(value):
        if isinstance(value, np.ndarray): return value.tolist()
        if isinstance(value, np.generic): return value.item()
        raise TypeError(type(value).__name__)
    with Path(a.output).open('x') as f:
        json.dump(result, f, default=serial, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
