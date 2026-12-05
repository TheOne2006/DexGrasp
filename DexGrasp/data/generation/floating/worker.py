"""Execute and checkpoint a single object/scale, using native refinement and evaluation."""
from dataclasses import asdict

import numpy as np
from omegaconf import OmegaConf

from .timing import stage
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


@stage("refine")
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
    from ..tabletop.scenes import pose_scenes
    poses = pose_scenes(scene)
    cache = make_bank(lambda: MixedRefinementCache(cfg, [p['scene'] for p in poses], qp_executor=pool))
    state = journal.state
    try:
        if not state['rows']:
            attempts = list(samples(scene, config['sampling']))
            seeds, details = {}, {}
            for i, pose in enumerate(poses):
                group = [a for a in attempts if a.get('official_pose_index') == pose.get('official_pose_index')]
                if not group:
                    continue
                projector = make_bank(lambda: ContactProjector(cache.hosts[i], recipe['families'], cfg,
                                          initializer.hand.spec['joint_order'], pose))
                point_key = [scene['dataset'], scene['object_id'], scene['scale_code'], 'points']
                if 'official_pose_index' in pose:
                    point_key.extend([pose['official_pose_index'], config['sampling'].get('pool_round', 1)])
                inputs, outcomes = initializer(pose, [a['id'] for a in group], [a['direction'] for a in group],
                    [a['noise_seed'] for a in group], seed_for(config['sampling']['seed'], *point_key), projector)
                seeds.update(inputs)
                details.update(outcomes)
            state['seeds'] = pack(seeds)
            state['rows'] = {item['id']: dict(**item, init=details[item['id']], controls=None,
                refine=None, eval=None) for item in attempts}
            journal.save()
            print(f"Initialized {len(attempts)} candidates, {len(seeds)} admitted", flush=True)
        seeds = unpack(state['seeds'])
        rows = state['rows']
        ids = [key for key in rows if key in seeds and rows[key]['refine'] is None]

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


@stage("eval")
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


@stage("prepare_and_publish")
def produce(config, scene, recipe, initializer, root, identity, owner, source=None):
    import torch
    from .records import atomic_json, scene_key, scene_path, read_scene
    from ..tabletop.scenes import pose_scenes
    for pose in pose_scenes(scene):
        check_assets(pose)
    journal = Progress(root, scene, identity)
    state = journal.state
    limits = stage_limits(config['execution'], torch.cuda.mem_get_info()[0])
    if source is None:
        refine_scene(config, scene, recipe, initializer, journal, limits['refine_candidates_max'])
    elif not state['rows']:
        original = read_scene(source, scene)
        state['rows'] = {row['id']: dict(row, eval=None) for row in original['candidates']}
        journal.save()
    if 'poses' in scene:
        from ..tabletop.evaluate import evaluate
        evaluate(scene, recipe, journal, limits['eval_direction_worlds_max'], config['pipeline']['eval'])
    else:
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
            if row['eval'].get('lift',{}).get('status') == 'UNKNOWN':
                pending.append(dict(id=key,stage='lift',controls=row['controls'],reason=row['eval']['lift']['reason']))
            for axis, value in row['eval']['directions'].items():
                if value['status'] == 'UNKNOWN':
                    pending.append(dict(id=key, stage='eval', axis=axis, controls=row['controls'],
                        reason=state.get('eval_faults', {}).get(key, {}).get(axis, value['error'])))
    if 'poses' in scene:
        for job in pending:
            job['official_pose_index'] = state['rows'][job['id']]['official_pose_index']
        for row in rows:
            row['score'] = (row['eval'] or {}).get('score')
            lift = (row['eval'] or {}).get('lift',{})
            if row['score'] is not None:
                row['outcome'] = 'PHYSICAL_FAILURE' if lift.get('status') == 'FAILED' else 'MEASURED'
            elif (row['init']['status'] == 'UNKNOWN' or (row['refine'] or {}).get('status') == 'CPU_PENDING'
                  or lift.get('status') in ('UNKNOWN','LIFTED')):
                row['outcome'] = 'UNKNOWN'
            else:
                row['outcome'] = 'INVALID'
    if pending:
        atomic_json(root/'cpu-pending'/(scene_key(scene)+'.json.gz'), dict(run_identity=identity,
                    scene=scene, pending=pending))
    atomic_json(scene_path(root, scene), dict(schema='tabletop-controls/v1' if 'poses' in scene else 'floating-controls/v1', run_identity=identity,
                scene_id=scene_key(scene), worker=owner, dataset=scene['dataset'], object_id=scene['object_id'],
                scale_code=scene['scale_code'], split=scene['split'], protocol=config['pipeline']['eval']['protocol'],
                backend=dict(refine='mujoco_warp', eval='mujoco_warp', ik='cpu', qp='cpu'),
                candidates=rows, cpu_pending=len(pending), launched_eval_world_steps=state.get('eval_world_steps', 0)))
    print(f"Published {scene['object_id']} scale {scene['scale_code']}, {len(rows)} candidates, {len(pending)} CPU jobs", flush=True)
