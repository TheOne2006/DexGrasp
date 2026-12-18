"""Execute and checkpoint a single object/scale, using native refinement and evaluation."""
from dataclasses import asdict

import numpy as np
from omegaconf import OmegaConf

from .capacity import stage_limits
from .config import verify
from .recovery import Progress, SceneInputError, isolate_batches, pack, simulation_fault, unpack
from .sampling import samples, seed_for


def clear_device():
    import gc
    import torch
    from DexGrasp.envs.dexonomy.physics.mujoco_warp_env import release_warp_scene_memory
    gc.collect()
    release_warp_scene_memory('cuda:0')
    torch.cuda.empty_cache()


def check_assets(scene):
    try:
        for name in ('scene', 'mesh'):
            verify(scene[name], scene[name + '_sha256'])
    except (FileNotFoundError, ValueError) as error:
        raise SceneInputError(str(error)) from error


def make_bank(factory):
    try:
        return factory()
    except (FileNotFoundError, ValueError) as error:
        # MuJoCo reports malformed scene XML, meshes and compiler errors as ValueError.
        raise SceneInputError(str(error)) from error


def refine_scene(config, scene, recipe, initializer, journal, limit):
    from DexGrasp.envs.dexonomy.stages.contact_projection import ContactProjector
    from DexGrasp.envs.dexonomy.stages.gen_grasp_warp_resident import MixedRefinementCache, refine_grasp_batch_mixed
    cfg = OmegaConf.create(recipe['refine_config'])
    pool = initializer.pool if config['execution'].get('refine_qp_executor') == 'ik_pool' else None
    cfg.update(dict(refine_policy='adjustment_only', refine_min_execution_slots=1,
                    isolate_refine_nonfinite=False,
                    refine_cpu_qp_workers=config['execution'].get('ik_processes_per_worker', 1) if pool else 0))
    if pool:
        cfg.refine_cpu_qp_executor = 'process'
    cache = make_bank(lambda: MixedRefinementCache(cfg, [scene['scene']], qp_executor=pool))
    state = journal.state
    try:
        if not state['rows']:
            attempts = list(samples(scene, config['sampling']))
            projector = make_bank(lambda: ContactProjector(cache.hosts[0], recipe['families'], cfg,
                                     initializer.hand.spec['joint_order'], scene))
            ids = [item['id'] for item in attempts]
            seeds, details = initializer(scene, ids, [item['direction'] for item in attempts],
                [item['noise_seed'] for item in attempts], seed_for(config['sampling']['seed'],
                scene['dataset'], scene['object_id'], scene['scale_code'], 'points'), projector)
            state['seeds'] = pack(seeds)
            state['rows'] = {item['id']: dict(**item, init=details[item['id']], controls=None,
                refine=None, eval=None) for item in attempts}
            journal.save()
            print(f"Initialized {len(ids)} candidates, {len(seeds)} admitted", flush=True)
        seeds = unpack(state['seeds'])
        rows = state['rows']
        ids = [key for key in seeds if rows[key]['refine'] is None]

        def execute(chunk):
            return refine_grasp_batch_mixed([seeds[key] for key in chunk], cfg, source_names=chunk,
                                            world_batch_size=len(chunk), model_cache=cache)

        def save(chunk, answers):
            for key, answer in zip(chunk, answers, strict=True):
                metrics = answer['metrics']
                rows[key]['refine'] = dict(success=bool(answer['success']), reason=metrics.get('failure_stage'),
                                            diagnostics=pack(metrics.get('adjustment_diagnostics')))
                if answer['success']:
                    item = answer['output_data']
                    controls = {stage: np.asarray(item[stage+'_qpos'][0], dtype=np.float32)
                                for stage in ('pregrasp', 'grasp', 'squeeze')}
                    if any(q.shape != (29,) or not np.isfinite(q).all() for q in controls.values()):
                        rows[key]['refine'] = dict(success=None, status='CPU_PENDING', reason='nonfinite_controls')
                    else:
                        rows[key].update(template=str(item['tmpl_name']), controls={s:q.tolist() for s,q in controls.items()})
            journal.save()

        def quarantine(key, reason):
            rows[key]['refine'] = dict(success=None, status='CPU_PENDING', reason=reason)
            journal.save()

        isolate_batches(ids, limit, execute, simulation_fault, clear_device, save, quarantine)
    finally:
        cache.close_traditional_qp_pool()


def evaluate_scene(scene, recipe, journal, limit):
    from DexGrasp.envs.dexonomy.stages.eval_floating_ramp import evaluate_direction_batch
    from DexGrasp.envs.dexonomy.stages.floating_force_ramp import AXIS_ORDER, DirectionResult, softmin_score
    from DexGrasp.envs.dexonomy.stages.three_pose_eval import EndpointBatcher
    state = journal.state
    axes = state['axes']
    worlds = []
    for row in state['rows'].values():
        if row['controls'] is None:
            continue
        controls = np.asarray([row['controls'][s] for s in ('pregrasp','grasp','squeeze')], dtype=np.float32)
        known = axes.setdefault(row['id'], {})
        worlds.extend((row['id'], scene['scene'], controls, i) for i, axis in enumerate(AXIS_ORDER) if axis not in known)
    if worlds:
        cfg = OmegaConf.create(recipe['eval_config'])
        bank = make_bank(lambda: EndpointBatcher(cfg, min(limit, len(worlds)), scene_paths=[scene['scene']]))
        def save(chunk, result):
            measured, steps = result
            if set(measured) != {(key, AXIS_ORDER[i]) for key, _, _, i in chunk}:
                raise ValueError('Missing or foreign evaluation direction')
            for (key, axis), result in measured.items():
                axes[key][axis] = asdict(result)
            state['eval_world_steps'] = state.get('eval_world_steps', 0) + steps
            journal.save()

        def quarantine(world, reason):
            key, _, _, i = world
            axis = AXIS_ORDER[i]
            axes[key][axis] = asdict(DirectionResult('UNKNOWN', 0, None, error=reason['type']))
            state.setdefault('eval_faults', {}).setdefault(key, {})[axis] = reason
            journal.save()

        try:
            isolate_batches(worlds, limit, lambda chunk: evaluate_direction_batch(chunk, bank),
                            simulation_fault, clear_device, save, quarantine)
        finally:
            bank.release_execution()
    for key, directions in axes.items():
        results = {axis: DirectionResult(**directions[axis]) for axis in AXIS_ORDER}
        state['rows'][key]['eval'] = dict(score=softmin_score(results), directions=directions)
    journal.save()


def produce(config, scene, recipe, initializer, root, identity, owner, source=None):
    import torch
    from .records import atomic_json, scene_key, scene_path, read_scene
    check_assets(scene)
    journal = Progress(root, scene, identity)
    state = journal.state
    limits = stage_limits(config['execution'], torch.cuda.mem_get_info()[0])
    if source is None:
        refine_scene(config, scene, recipe, initializer, journal, limits['refine_candidates_max'])
    elif not state['rows']:
        original = read_scene(source, scene)
        state['rows'] = {row['id']: dict(row, eval=None) for row in original['candidates']}
        journal.save()
    evaluate_scene(scene, recipe, journal, limits['eval_direction_worlds_max'])
    rows = list(state['rows'].values())
    if [row['id'] for row in rows] != [i['id'] for i in samples(scene, config['sampling'])]:
        raise ValueError('Candidate inventory differs on publication')
    pending = []
    for row in rows:
        key = row['id']
        if row['init'].get('status') == 'UNKNOWN' and source is None:
            pending.append(dict(id=key, stage='init', noise_seed=row['noise_seed'], direction=row['direction'],
                                details=row['init']))
        if (row['refine'] or {}).get('status') == 'CPU_PENDING' and source is None:
            pending.append(dict(id=key, stage='refine', input=state['seeds'][key], reason=row['refine']['reason']))
        if row['eval']:
            for axis, value in row['eval']['directions'].items():
                if value['status'] == 'UNKNOWN':
                    pending.append(dict(id=key, stage='eval', axis=axis, controls=row['controls'],
                        reason=state.get('eval_faults', {}).get(key, {}).get(axis, value['error'])))
    if pending:
        atomic_json(root/'cpu-pending'/(scene_key(scene)+'.json.gz'), dict(run_identity=identity,
                    scene=scene, pending=pending))
    from DexGrasp.envs.closed_loop import mode
    atomic_json(scene_path(root, scene), dict(grasp_control=mode(), schema='floating-controls/v1', run_identity=identity,
                scene_id=scene_key(scene), worker=owner, dataset=scene['dataset'], object_id=scene['object_id'],
                scale_code=scene['scale_code'], split=scene['split'], protocol=config['pipeline']['eval']['protocol'],
                backend=dict(refine='mujoco_warp', eval='mujoco_warp', ik='cpu', qp='cpu'),
                candidates=rows, cpu_pending=len(pending), launched_eval_world_steps=state.get('eval_world_steps', 0)))
    print(f"Published {scene['object_id']} scale {scene['scale_code']}, {len(rows)} candidates, {len(pending)} CPU jobs", flush=True)
