"""Candidate-parallel CPU IK. Spawned children load only the hand and numeric libraries."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import os


def _initialize(hand_assets):
    # Called before unpickling the first job (which contains NumPy arrays).
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        os.environ[key] = '1'
    from dexgrasp.geometry.direction import official_wrist_definition
    from dexgrasp.geometry.hand import URDFHand
    from ..config import verify

    global _hand
    spec = hand_assets['spec']
    verify(spec['path'], spec['sha256'])
    _hand = URDFHand(spec['path'])
    verify(_hand.urdf_path, hand_assets['urdf_sha256'])
    _hand.spec['direction_condition'] = official_wrist_definition(_hand.spec)


def _decode(job):
    import numpy as np
    from dexgrasp.geometry.decode import decode_keypoints
    from dexgrasp.test.physics_input import world_hand_pose

    identity, keypoints, direction, rotation, origin = job
    row = {'status': 'INVALID', 'stages': {}}
    if not np.isfinite(keypoints).all():
        row['reason'] = 'nonfinite_keypoints'
        return identity, row, None
    grasp = None
    try:
        for name, generated in zip(('pregrasp', 'grasp', 'squeeze'), keypoints, strict=True):
            pose = decode_keypoints(generated, _hand, direction)
            error = float(pose['reconstruction_error_m'])
            row['stages'][name] = dict(ik_success=bool(pose['ik_success']),
                                       joint_limits_valid=bool(pose['joint_limits_valid']),
                                       error_m=error if np.isfinite(error) else None)
            if name == 'grasp':
                grasp = world_hand_pose(pose, world_from_input_R=rotation, world_from_input_t=origin,
                                        official_from_decoded_R=_hand.spec['official_from_grasp_rotation'])
        if not all(p['ik_success'] and p['joint_limits_valid'] for p in row['stages'].values()):
            row['reason'] = 'ik_or_joint_limits'
            grasp = None
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
        row.update(status='UNKNOWN', reason=str(error))
        grasp = None
    return identity, row, grasp


def create_pool(workers, hand_assets):
    """One long-lived pool per GPU worker. No CUDA state or lock FDs are inherited."""
    return ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn'),
                               initializer=_initialize, initargs=(hand_assets,))


def decode_batch(pool, ids, keypoints, directions, rotation, origin):
    jobs = ((cid, keys, direction, rotation, origin)
            for cid, keys, direction in zip(ids, keypoints, directions, strict=True))
    # map preserves source order including INVALID/UNKNOWN attempts.
    return pool.map(_decode, jobs)
