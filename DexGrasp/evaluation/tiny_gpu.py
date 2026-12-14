"""Run one GPU shard of the frozen Floating or Tabletop Tiny test for one checkpoint."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np
from DexGrasp.envs.sharpa_control import CONTROL_POLICY

from DexGrasp.artifacts import sha256
from DexGrasp.evaluation.tiny_ik import FINITE_CONTROLS, solve_finite_candidate


def condition_keys(cfg):
    """Use point + direction for masked checkpoints, and depth when required."""
    keys = ('object_points', 'grasp_direction_cmd')
    if 'scene_points' in cfg.condition_keys:
        keys += ('scene_points', 'scene_mask')
    if set(cfg.condition_keys) == set(keys):
        return keys
    if set(cfg.condition_keys) != {*keys, 'h32'}:
        raise ValueError('Unsupported Tiny input conditions')
    return keys if getattr(cfg, 'optional_grasp_conditions', False) else (*keys, 'h32')


def latent_pool(pool_seeds):
    """Keep the exact frozen per-candidate CPU noise/probe sequence across batching."""
    import torch
    noise, probes = [], []
    for seed in pool_seeds:
        for candidate in range(100):
            rng = torch.Generator().manual_seed(int(seed) + candidate)
            initial = torch.randn((3, 21, 3), generator=rng)
            noise.append(initial)
            probes.append((torch.randint(0, 2, initial.shape, generator=rng) * 2 - 1).float())
    return torch.stack(noise), torch.stack(probes)


def generate(model, points, plan, index, scene_observation=None, sample_steps=5, condition_batch=1):
    import torch
    from DexGrasp.inference.sampling import repeat_context
    from DexGrasp.inference.likelihood import integrate
    center = points.mean(axis=0, dtype=np.float64).astype(np.float32)
    cloud = torch.as_tensor((points - center) / model.cfg.coord_scale_m, device='cuda')[None]
    geometry = dict(object_points=cloud)
    if scene_observation is not None:
        scene_points, mask = scene_observation
        geometry['scene_points'] = torch.as_tensor((scene_points-center) / model.cfg.coord_scale_m, device='cuda')[None]
        geometry['scene_mask'] = torch.as_tensor(mask, dtype=torch.bool, device='cuda')[None]
    selected, keypoints, ranks, scores = [], [], [], []
    random = plan['random_id'][index]
    use_depth = 'h32' in condition_keys(model.cfg)
    for begin in range(0, len(plan['pool_seed'][index]), condition_batch):
        end = min(begin+condition_batch, len(plan['pool_seed'][index])); count=end-begin
        noise, probes = latent_pool(plan['pool_seed'][index, begin:end])
        inputs = {k:v.expand(count,*v.shape[1:]).contiguous() for k,v in geometry.items()}
        inputs['grasp_direction_cmd'] = torch.as_tensor(plan['dirs'][index,begin:end],device='cuda')
        if use_depth:inputs['h32']=torch.as_tensor(plan['h32'][index,begin:end],device='cuda').reshape(count,1)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            with torch.no_grad():context=repeat_context(model.encode(inputs,cache_kv=True),100)
            state,prior,change=integrate(lambda x,t:model(x,t,context),noise.cuda(),probes.cuda(),sample_steps)
            poses=(model.cfg.absolute_state(state).float().detach().cpu().numpy()*model.cfg.coord_scale_m+center).reshape(count,100,3,21,3)
        block_scores=(prior+change).detach().cpu().numpy().reshape(count,100)
        if not np.isfinite(block_scores).all():raise ValueError('CNF produced a nonfinite score')
        for local,condition in enumerate(range(begin,end)):
            score=block_scores[local];top=np.argsort(-score,kind='stable')[:10]
            ranks.append(top);scores.append(score)
            for candidate in np.union1d(random[condition],top):
                selected.append((index*36+condition,candidate));keypoints.append(poses[local,candidate])
    return dict(ids=np.asarray(selected),keys=np.asarray(keypoints),random=random,top=np.asarray(ranks),scores=np.asarray(scores))


def initialize_ik(spec_path):
    from DexGrasp.geometry.hand import URDFHand
    from DexGrasp.geometry.direction import official_wrist_definition
    global _hand
    _hand = URDFHand(spec_path)
    _hand.spec['direction_condition'] = official_wrist_definition(_hand.spec)


def solve_grasp_chunk(points, directions, order, pose):
    """CPU process entry. The initialized hand is private to this pool worker."""
    import time
    from scipy.spatial.transform import Rotation
    from .tiny_ik import solve_frame
    start = time.monotonic()
    world = Rotation.from_quat(pose[3:], scalar_first=True).as_matrix()
    alignment = np.asarray(_hand.spec['official_from_grasp_rotation'])
    rows = [solve_frame(k, _hand, d, order, pose, world, alignment, bounded=True)
            for k, d in zip(points, directions, strict=True)]
    controls, diagnostics = zip(*rows, strict=True)
    return np.stack(controls), np.stack(diagnostics), start, time.monotonic()


def solve_candidate(job):
    return solve_finite_candidate(job, _hand)


def run_object(args, model, plan, points, cfg, index, pool, signature):
    from DexGrasp.evaluation.prediction_eval import _replay_host
    from DexGrasp.evaluation.tiny_physics import evaluate_object

    directory = args.output / f'{index:03d}'
    directory.mkdir(parents=True, exist_ok=True)
    scene = str((args.assets / f'{index:03d}' / f'{args.environment}.npy').resolve(strict=True))
    identity = dict(signature, index=index, object_id=str(plan['object_id'][index]), scene_sha256=sha256(scene))
    receipt = directory / 'results.json'
    with (directory / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if receipt.exists():
            previous = json.loads(receipt.read_text())
            if previous['identity'] != identity or previous['inputs_sha256'] != sha256(directory/'inputs.npz'):
                raise ValueError(f'Existing output has different inputs: {directory}')
            return
        start = time.monotonic()
        if args.environment == 'tabletop':
            from DexGrasp.evaluation.tiny_tabletop import prepare_scene, evaluate_tabletop
            host, geometry = prepare_scene(scene, cfg.hand.xml_path, identity['object_id'],
                                           plan['tabletop_pose'][index], int(plan['pool_seed'][index, 0]),
                                           'scene_points' in model.cfg.condition_keys, args.table_half_width)
            generated = generate(model, points[index], plan, index, geometry, args.sample_steps, args.condition_batch)
            evaluate_object = evaluate_tabletop
        else:
            generated = generate(model, points[index], plan, index, sample_steps=args.sample_steps, condition_batch=args.condition_batch)
            host, *_ = _replay_host('floating', scene, cfg.hand.xml_path)
        native_model = host._model
        if args.environment == 'tabletop':
            import mujoco
            from DexGrasp.envs.sharpa_control import EFFORT
            actuator_joints = native_model.actuator_trnid[:, 0]
            actuator_names = [native_model.joint(int(j)).name.removeprefix(host._cfg.hand_prefix) for j in actuator_joints]
            caps = np.array([EFFORT[name] for name in actuator_names])
            np.testing.assert_array_equal(native_model.actuator_forcerange, np.column_stack((-caps,caps)))
            assert native_model.actuator_forcelimited.all() and not native_model.actuator_ctrllimited.any()
            assert not int(native_model.opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_GRAVITY)
            np.testing.assert_allclose(native_model.opt.gravity, [0,0,-9.8], atol=0,rtol=0)
            physics_actual = dict(gravity=native_model.opt.gravity.tolist(),disableflags=int(native_model.opt.disableflags),
                timestep=float(native_model.opt.timestep),actuator_names=actuator_names,
                actuator_forcerange=native_model.actuator_forcerange.tolist(),
                all_torque_limited=True,position_control_overdrive=True,control_policy=CONTROL_POLICY)
            (directory/'physics-actual.json').write_text(json.dumps(physics_actual,indent=2)+'\n')
        names = json.loads(args.hand.read_text())['joint_order']
        order = [names.index(native_model.joint(j).name.removeprefix(host._cfg.hand_prefix))
                 for j in range(native_model.njnt) if 7 <= native_model.jnt_qposadr[j] < 29]
        if sorted(order) != list(range(22)):
            raise ValueError('Expected all 22 hand joints')
        pose = host.get_active_obj_pose().copy()
        jobs = ((k, plan['dirs'][index, int(j) % 36], order, pose)
                for (j, _), k in zip(generated['ids'], generated['keys']))
        ends, diagnostics, valid = zip(*pool.map(solve_candidate, jobs, chunksize=4))
        ends = np.asarray(ends, dtype=np.float32)
        inputs_path = directory / 'inputs.npz'
        with (directory/'inputs.partial').open('wb') as stream:
            np.savez(stream, **generated, endpoints=ends, diag=diagnostics, valid=valid)
        (directory/'inputs.partial').replace(inputs_path)
        samples = [(f'{j}/{k}', scene, q) for (j, k), q, usable in zip(generated['ids'], ends, valid) if usable]
        rows = evaluate_object(samples, cfg, host, args.worlds) if samples else {}
        if set(rows) != {key for key, _, _ in samples}:
            raise RuntimeError('Physics result IDs do not match the executable candidates')
        ik_unknown = {f'{j}/{k}': 'missing_or_nonfinite_controls'
                      for (j, k), usable in zip(generated['ids'], valid) if not usable}
        report = dict(identity=identity, ik_unknown=ik_unknown, inputs_sha256=sha256(inputs_path),
                      rows=rows, seconds=time.monotonic()-start)
        partial = directory / 'results.partial'
        partial.write_text(json.dumps(report, allow_nan=False, default=lambda a: a.tolist()))
        partial.replace(receipt)
        print(f"{index}: {len(rows)}/{len(valid)} simulated in {report['seconds']:.1f}s", flush=True)


def main():
    from omegaconf import OmegaConf
    from DexGrasp.models.checkpoint import load_model
    from DexGrasp.models.registry import configure_execution
    from DexGrasp.envs.runtime import require_mixed_warp

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'plan', 'assets', 'hand', 'recipe', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--environment', choices=('floating', 'tabletop'), default='floating')
    parser.add_argument('--table-half-width', type=float, default=.20, help='Scene-conditioned table patch half-width (m)')
    parser.add_argument('--condition-batch', type=int, choices=(1,2,4), default=1)
    parser.add_argument('--sample-steps', type=int, default=5)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--objects', type=int, nargs='+', help='Optional subset of object indices')
    parser.add_argument('--ik-workers', type=int, default=8)
    parser.add_argument('--worlds', type=int, default=2560)
    args = parser.parse_args()
    if (args.sample_steps < 1 or not 0 <= args.shard < args.shards or args.ik_workers < 1 or args.worlds < 1
            or not 0 < args.table_half_width < float('inf')):
        parser.error('Invalid shard or worker capacity')
    physics_profile = require_mixed_warp()
    signature = {key: sha256(getattr(args, key)) for key in ('checkpoint', 'plan', 'hand', 'recipe')}
    signature.update(schema='tiny-floating-gpu/v2', sample_steps=args.sample_steps, condition_batch=args.condition_batch, control_policy=CONTROL_POLICY, admission_policy=FINITE_CONTROLS,
                     physics_profile=physics_profile, observations=sha256(args.assets/'observations.npz'))
    if args.environment == 'tabletop':
        signature.update(schema='tiny-tabletop-gpu/v2', table_half_width_m=args.table_half_width,
                         scene_binding='scale011_pose000', lift_protocol='tabletop-squeeze-relative/v1',
                         fixed_protocol='world-1mg-squeeze-relative/v1')
    cfg = OmegaConf.create(json.loads(args.recipe.read_text())['eval_config'])
    cfg.eval_nccdmax = 128
    model, state = load_model(args.checkpoint, 'cuda')
    configure_execution(model, dict(state['config'], compile_transformer=False))
    del state
    model.eval().requires_grad_(False)
    keys = condition_keys(model.cfg)
    if 'scene_points' in keys and args.environment != 'tabletop':
        raise ValueError('Scene-conditioned models require tabletop assets')
    signature.update(condition_keys=list(keys), h32_is_input='h32' in keys)
    with np.load(args.plan) as source:
        plan = {key: source[key] for key in ('pool_seed', 'random_id', 'dirs', 'h32', 'object_id')}
    if plan['random_id'].shape != (len(plan['object_id']), 36, 10):
        raise ValueError('Expected 36 conditions and ten random IDs per object')
    with np.load(args.assets/'observations.npz') as observations:
        points = observations['points']
        if args.environment == 'tabletop':
            plan['tabletop_pose'] = observations['tabletop_pose']
            if plan['tabletop_pose'].shape != (len(plan['object_id']), 7):
                raise ValueError('Expected one pose000 per planned object')
    if points.shape != (len(plan['object_id']), 1024, 3):
        raise ValueError('Expected one 1024-point observation per planned object')
    objects = range(len(points)) if args.objects is None else args.objects
    with ProcessPoolExecutor(args.ik_workers, mp_context=multiprocessing.get_context('spawn'),
                             initializer=initialize_ik, initargs=(args.hand,)) as pool:
        for index in objects:
            if not 0 <= index < len(plan['object_id']):
                raise ValueError(f'Invalid object index {index}')
            if index % args.shards == args.shard:
                run_object(args, model, plan, points, cfg, index, pool, signature)


if __name__ == '__main__':
    main()
