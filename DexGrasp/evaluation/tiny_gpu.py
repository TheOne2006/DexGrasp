"""Run one GPU shard of the frozen Tiny test for one checkpoint."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np

from DexGrasp.artifacts import sha256


def generate(model, points, plan, index, scene_observation=None):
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
    for condition, pool_seed in enumerate(plan['pool_seed'][index]):
        noise, probes = [], []
        for candidate in range(100):
            rng = torch.Generator().manual_seed(int(pool_seed) + candidate)
            initial = torch.randn((3, 21, 3), generator=rng)
            noise.append(initial)
            probes.append((torch.randint(0, 2, initial.shape, generator=rng) * 2 - 1).float())
        inputs = dict(geometry, grasp_direction_cmd=torch.as_tensor(plan['dirs'][index, condition], device='cuda')[None])
        if 'h32' in model.cfg.condition_keys:
            inputs['h32'] = torch.as_tensor(plan['h32'][index, condition], device='cuda').reshape(1, 1)
        if set(inputs) != set(model.cfg.condition_keys):
            raise ValueError(f'Unsupported Tiny input contract: {model.cfg.condition_keys}')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            with torch.no_grad():
                context = repeat_context(model.encode(inputs, cache_kv=True), 100)
            state, prior, change = integrate(lambda x, t: model(x, t, context),
                                            torch.stack(noise).cuda(), torch.stack(probes).cuda(), 5)
            poses = model.cfg.absolute_state(state).float().detach().cpu().numpy() * model.cfg.coord_scale_m + center
        score = (prior + change).detach().cpu().numpy()
        if not np.isfinite(score).all():
            raise ValueError('CNF produced a nonfinite score')
        top = np.argsort(-score, kind='stable')[:10]
        ranks.append(top)
        scores.append(score)
        for candidate in np.union1d(random[condition], top):
            selected.append((index * 36 + condition, candidate))
            keypoints.append(poses[candidate])
    return dict(ids=np.asarray(selected), keys=np.asarray(keypoints), random=random,
                top=np.asarray(ranks), scores=np.asarray(scores))


def initialize_ik(spec_path):
    from DexGrasp.geometry.hand import URDFHand
    from DexGrasp.geometry.direction import official_wrist_definition
    global _hand
    _hand = URDFHand(spec_path)
    _hand.spec['direction_condition'] = official_wrist_definition(_hand.spec)


def solve_candidate(job):
    from scipy.spatial.transform import Rotation
    from DexGrasp.geometry.inverse_kinematics import decode_keypoints

    keypoints, direction, order, object_pose = job
    world = Rotation.from_quat(object_pose[3:], scalar_first=True).as_matrix()
    alignment = np.asarray(_hand.spec['official_from_grasp_rotation'])
    endpoints, diagnostics = [], []
    valid = True
    for frame, points in enumerate(keypoints):
        pose = decode_keypoints(points, _hand, direction.copy(), enforce_joint_limits=True)
        wrist = Rotation.from_matrix(world @ pose['R'] @ alignment.T).as_quat(scalar_first=True)
        native = np.r_[world @ pose['t'] + object_pose[:3], wrist, pose['q'][order]]
        valid &= np.isfinite(native).all() and pose['joint_limits_valid'] and (frame == 2 or pose['ik_success'])
        endpoints.append(native)
        diagnostics.append([pose['optimizer_success'], pose['joint_limits_valid'],
                            pose['reconstruction_error_m'], pose['palm_registration_error_m']])
    return endpoints, diagnostics, valid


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
            generated = generate(model, points[index], plan, index, geometry)
            evaluate_object = evaluate_tabletop
        else:
            generated = generate(model, points[index], plan, index)
            host, *_ = _replay_host('floating', scene, cfg.hand.xml_path)
        native_model = host._model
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
        rows = evaluate_object(samples, cfg, host, args.worlds)
        if set(rows) != {key for key, _, _ in samples}:
            raise RuntimeError('Physics result IDs do not match the executable candidates')
        report = dict(identity=identity, inputs_sha256=sha256(inputs_path), rows=rows, seconds=time.monotonic()-start)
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
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--objects', type=int, nargs='+', help='Optional subset of object indices')
    parser.add_argument('--ik-workers', type=int, default=8)
    parser.add_argument('--worlds', type=int, default=2560)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards or args.ik_workers < 1 or args.worlds < 1 or not 0 < args.table_half_width < float('inf'):
        parser.error('Invalid shard or worker capacity')
    require_mixed_warp()
    signature = {key: sha256(getattr(args, key)) for key in ('checkpoint', 'plan', 'hand', 'recipe')}
    signature.update(schema='tiny-floating-gpu/v1', observations=sha256(args.assets/'observations.npz'))
    if args.environment == 'tabletop':
        signature.update(schema='tiny-tabletop-gpu/v1', table_half_width_m=args.table_half_width,
                         scene_binding='scale011_pose000', lift_protocol='tabletop-squeeze-relative/v1',
                         fixed_protocol='world-1mg-squeeze-relative/v1')
    cfg = OmegaConf.create(json.loads(args.recipe.read_text())['eval_config'])
    cfg.eval_nccdmax = 128
    model, state = load_model(args.checkpoint, 'cuda')
    configure_execution(model, dict(state['config'], compile_transformer=False))
    del state
    model.eval().requires_grad_(False)
    with np.load(args.plan) as source:
        plan = {key: source[key] for key in ('pool_seed', 'random_id', 'dirs', 'h32', 'object_id')}
    if plan['random_id'].shape != (len(plan['object_id']), 36, 10):
        raise ValueError('Expected 36 conditions and ten random IDs per object')
    with np.load(args.assets/'observations.npz') as observations:
        points = observations['points']
        if args.environment == 'tabletop':
            plan['tabletop_pose'] = observations['tabletop_pose']
            if plan['tabletop_pose'].shape != (len(plan['object_id']), 7) or len(points) != len(plan['object_id']):
                raise ValueError('Tiny tabletop assets and plan must cover the same objects')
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
