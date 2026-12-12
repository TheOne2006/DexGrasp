"""Decode a frozen paired keypoint bundle with bounded approach and unconstrained squeeze."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
from DexGrasp.envs.sharpa_control import CONTROL_POLICY
from scipy.spatial.transform import Rotation

from DexGrasp.artifacts import recorded_path, sha256 as digest
from DexGrasp.geometry.inverse_kinematics import decode_keypoints
from DexGrasp.evaluation.formal import official_hand
from DexGrasp.evaluation.frozen import save

MODELS = ('A1', 'A2', 'B1', 'B2', 'D1', 'D2', 'G7', 'G7_GT', 'GT')


def read(path):
    return json.loads(path.read_bytes())


def install_fk(hand, bundle):
    """Use the frozen hand's validated FK if present. Check extrapolation too."""
    if not (bundle / 'hand_fk.so').is_file():
        return
    if digest(bundle / 'hand_fk.so') != read(bundle / 'fk_validation.json')['library']:
        raise ValueError('Frozen FK library checksum mismatch')
    fn = ctypes.CDLL(str(bundle / 'hand_fk.so')).hand_fk
    vector = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    fn.argtypes = [vector, vector, vector, ctypes.c_int]
    fn.restype = None

    def fast(q, *, jacobian=False):
        points = np.empty((21, 3))
        jac = np.empty((21, 3, 22)) if jacobian else np.empty(1)
        fn(np.ascontiguousarray(q, dtype=np.float64), points, jac, int(jacobian))
        return (points, jac) if jacobian else points

    for q in (hand.lower - .25, hand.upper + .25, (hand.lower + hand.upper) / 2):
        for py, cpp in zip(hand.fk(q, jacobian=True), fast(q, jacobian=True)):
            np.testing.assert_allclose(py, cpp, atol=1e-13, rtol=0)
    hand.fk = fast


def decode_block(job):
    group, start, stop = job
    n = stop - start
    poses = np.full((n, 3, 29), np.nan)
    max_mm = np.full((n, 3), np.nan)
    failures = Counter()
    if group == 'GT':
        poses[:] = raw_gt[start:stop]
        targets = gt_keys[rows[start:stop]].astype(float) * coord_scale
    else:
        targets = predictions[group][start:stop]
    for i, triple in enumerate(targets):
        idx = start + i
        for stage, target in enumerate(triple):
            try:
                if group == 'GT':
                    pose = poses[i, stage]
                    rot = Rotation.from_quat(pose[3:7], scalar_first=True).as_matrix() @ basis
                    rebuilt = hand.world_keypoints(rot, pose[:3] - center[idx], pose[7:])
                else:
                    result = decode_keypoints(target, hand, directions[idx], enforce_joint_limits=stage != 2)
                    rebuilt = result['reconstructed_keypoints']
                    quat = Rotation.from_matrix(result['R'] @ basis.T).as_quat(scalar_first=True)
                    poses[i, stage] = np.r_[result['t'] + center[idx], quat, result['q']]
                error = np.linalg.norm(rebuilt - target, axis=1).max() * 1000.
                if not np.isfinite(error) or not np.isfinite(poses[i, stage]).all():
                    raise FloatingPointError('Nonfinite target or decoded pose')
                max_mm[i, stage] = error
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                failures[type(exc).__name__] += 1
                poses[i, stage] = np.nan
    return group, start, poses, max_mm, failures


def main():
    global hand, basis, predictions, raw_gt, gt_keys, rows, coord_scale, center, directions
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, required=True)
    args = parser.parse_args()
    root = args.bundle.resolve()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    protocol = read(root / 'protocol.json')
    dataset = recorded_path(protocol['dataset'])
    packed = read(dataset / 'packed.json')
    coord_scale = packed['coord_scale_m']
    source_hashes = {}
    plan_file = root / 'paired.npz'
    if digest(plan_file) != protocol['suites']['paired']['sha256']:
        raise ValueError('Changed candidate plan')
    with np.load(plan_file) as plan:
        rows, units, directions = (plan[k] for k in ('row', 'unit', 'dirs'))
    n = len(rows)
    assert n == len(np.unique(rows)) == 10390
    assert len(np.unique(units)) == 1039 and set(Counter(units).values()) == {10}
    obs = np.load(dataset / 'observation_index.npy', mmap_mode='r')[rows]
    center = np.load(root / 'centers.npy')[obs]
    hand = official_hand(dataset / 'hand/hand_spec.json')
    install_fk(hand, root)
    basis = np.asarray(hand.spec['official_from_grasp_rotation'])
    gt_path = root / 'gt_paired_object_frame.npy'
    assert digest(gt_path) == read(root / 'poses/paired/ready.json')['hashes']['GT']
    raw_gt = np.load(gt_path, mmap_mode='r')
    gt_keys = np.load(dataset / 'keypoints_gt.npy', mmap_mode='r')
    predictions = {}
    for group in MODELS[:-1]:
        model, suite = ('G7', 'gt_anchor') if group == 'G7_GT' else (group, 'paired')
        folder = root / model / suite
        generation = read(folder / 'generation.json')
        assert generation['count'] == n
        assert generation['identity']['model'] == protocol['models']['Full300_' + model]['sha256']
        if suite == 'gt_anchor':
            assert digest(root / 'gt_anchor.npz') == digest(plan_file)
        all_xyz = np.full((n, 3, 21, 3), np.nan, dtype='f4')
        for part in sorted(folder.glob('*.npz')):
            meta = read(part.with_suffix('.json'))
            sha = digest(part)
            assert sha == meta['sha256'] and meta['identity'] == generation['identity']
            source_hashes[str(part.relative_to(root))] = sha
            with np.load(part) as shard:
                idx = shard['indices']
                expected = np.arange(int(part.stem), min(int(part.stem) + 1024, n))
                np.testing.assert_array_equal(idx, expected)
                all_xyz[idx] = shard['keypoints_centered_m']
        predictions[group] = all_xyz
    jobs = [(g, i, min(i+96, n)) for i in range(0, n, 96) for g in MODELS]
    target = {g: np.full((n, 3, 29), np.nan) for g in MODELS}
    errors = {g: np.full((n, 3), np.nan) for g in MODELS}
    failures = Counter()
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('fork')) as pool:
        futures = [pool.submit(decode_block, job) for job in jobs]
        for count, future in enumerate(as_completed(futures), 1):
            g, start, values, err, counts = future.result()
            target[g][start:start+len(values)] = values
            errors[g][start:start+len(values)] = err
            failures.update(counts)
            if count % 50 == 0:
                print('IK blocks', count, '/', len(jobs), flush=True)
    for g in MODELS:
        path = out / (g + '.npz')
        tmp = path.with_suffix('.partial')
        with tmp.open('wb') as f:
            np.savez(f, qpos=target[g], max_mm=errors[g], rows=rows, units=units,
                     lower=hand.lower, upper=hand.upper)
        tmp.replace(path)
    save(out / 'ready.json', dict(control_policy=CONTROL_POLICY, groups=list(MODELS), aliases={'C1':'B2','C2':'A2'},
         keypoint_sha256=source_hashes, plan_sha256=digest(plan_file), raw_gt_sha256=digest(gt_path),
         failures=dict(failures), input_bundle=str(root), output_sha256={g:digest(out/(g+'.npz')) for g in MODELS}))
    print('IK complete', flush=True)


if __name__ == '__main__':
    main()
