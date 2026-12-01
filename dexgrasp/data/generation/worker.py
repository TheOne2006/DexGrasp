"""Execute one group of compatible floating scenes on the worker's assigned GPU."""
import time

import numpy as np
from omegaconf import OmegaConf

from dexonomy.op.contact_projection import ContactProjector
from dexonomy.op.three_pose_eval import evaluate_endpoints
from dexonomy.op.gen_grasp_warp_resident import MixedRefinementCache, refine_grasp_batch_mixed

from dexonomy.op.world_batches import capacity_batches

from .capacity import stage_limits
from .sampling import samples, seed_for


def generate_group(config, scenes, recipe, initializer):
    times = {}
    start = time.perf_counter()
    paths = [scene['scene'] for scene in scenes]
    refine = OmegaConf.create(recipe['refine_config'])
    refine.refine_policy = 'adjustment_only'
    refine.refine_cpu_qp_workers = 0
    refine.refine_min_execution_slots = 1
    cache = MixedRefinementCache(refine, paths)
    times['refine_bank_s'] = time.perf_counter()-start
    start = time.perf_counter()
    seeds, rows = {}, {}
    by_scene = {}
    for i, scene in enumerate(scenes):
        attempts = list(samples(scene, config['sampling']))
        ids = [x['id'] for x in attempts]
        by_scene[scene['scene']] = ids
        if initializer is None:
            from .init.dexonomy import native_seeds
            generated, metadata = native_seeds(scene, attempts, recipe, config['pipeline']['init'])
        else:
            projector = ContactProjector(cache.hosts[i], recipe['families'], refine,
                                         initializer.hand.spec['joint_order'], scene)
            generated, metadata = initializer(scene, ids, [x['direction'] for x in attempts],
                [x['noise_seed'] for x in attempts], seed_for(config['sampling']['seed'],
                scene['dataset'], scene['object_id'], scene['scale_code'], 'points'), projector)
        print(f"init {scene['dataset']}/{scene['object_id']}/{scene['scale_code']} "
              f"{len(generated)}/{len(attempts)}", flush=True)
        seeds.update(generated)
        for attempt in attempts:
            identity = attempt['id']
            rows[identity] = dict(**attempt, init=metadata[identity], controls=None, refine=None, eval=None)
    times['init_ik_contact_s'] = time.perf_counter()-start
    start = time.perf_counter()
    inputs = []
    import torch
    limits = stage_limits(config['execution'], torch.cuda.mem_get_info()[0])
    n = limits['refine_candidates_max']
    ids = list(seeds)
    def apply_refine(chunk):
        return refine_grasp_batch_mixed([seeds[k] for k in chunk], refine,
            source_names=chunk, world_batch_size=n, model_cache=cache)
    qp_times = []
    for chunk, answers in capacity_batches(ids, n, apply_refine):
        print(f"refine {len(chunk)} candidates", flush=True)
        if len(answers) != len(chunk):
            raise ValueError("Refinement lost a candidate")
        for identity, answer in zip(chunk, answers):
            metrics = answer['metrics']
            timing = metrics.get('timings', {})
            if 'cpu_qp_s' in timing:
                qp_times.append(timing['cpu_qp_s'])
            rows[identity]['refine'] = dict(success=bool(answer['success']),
                reason=metrics.get('failure_stage'), diagnostics=metrics.get('adjustment_diagnostics'))
            if answer['success']:
                item = answer['output_data']
                controls = {stage: np.asarray(item[stage+'_qpos'][0], dtype=np.float32)
                            for stage in ('pregrasp','grasp','squeeze')}
                rows[identity]['controls'] = {s: p.tolist() for s,p in controls.items()}
                rows[identity]['template'] = str(item['tmpl_name'])
                inputs.append((identity, item['scene_path'], np.stack(list(controls.values()))))
    times['refine_s'] = time.perf_counter()-start
    cache.close_traditional_qp_pool()
    del cache
    start = time.perf_counter()
    launched = 0
    if inputs:
        evalcfg = OmegaConf.create(recipe['eval_config'])
        scores, launched = evaluate_endpoints(inputs, evalcfg, config['pipeline']['eval']['protocol'],
                                             limits['eval_direction_worlds_max'])
        for identity, score in scores.items():
            rows[identity]['eval'] = score
    times['eval_s'] = time.perf_counter()-start
    summary = dict(attempts=len(rows), init_valid=len(ids), executable=len(inputs),
                   scored=sum(r['eval'] is not None and r['eval']['score'] is not None for r in rows.values()),
                   launched_eval_world_steps=launched, batch_limits=limits,
                   eval_direction_worlds=len(inputs)*6, seconds=times,
                   refine_cpu_qp_s=sum(qp_times) if qp_times else None)
    return {path: [rows[k] for k in keys] for path, keys in by_scene.items()}, summary
