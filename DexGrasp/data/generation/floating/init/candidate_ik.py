"""Candidate-parallel CPU IK. Spawned children load only the hand and numeric libraries."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from functools import partial
import os

from .stage_admission import FINITE_CONTROLS, LEGACY, SQUEEZE_DIAGNOSTIC


def _initialize(hand_assets):
    # Called before unpickling the first job (which contains NumPy arrays).
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'RAYON_NUM_THREADS'):
        os.environ[key] = '1'
    from DexGrasp.geometry.direction import official_wrist_definition
    from DexGrasp.geometry.hand import URDFHand
    from ..config import verify

    global _hand
    spec = hand_assets['spec']
    verify(spec['path'], spec['sha256'])
    _hand = URDFHand(spec['path'])
    verify(_hand.urdf_path, hand_assets['urdf_sha256'])
    _hand.spec['direction_condition'] = official_wrist_definition(_hand.spec)


def _decode(job):
    import numpy as np
    from DexGrasp.geometry.inverse_kinematics import decode_keypoints
    from DexGrasp.geometry.frames import world_hand_pose

    identity, keypoints, direction, rotation, origin = job
    row = {'status': 'INVALID', 'stages': {}}
    if not np.isfinite(keypoints).all():
        row['reason'] = 'nonfinite_keypoints'
        return identity, row, None
    grasp = None
    try:
        for name, generated in zip(('pregrasp', 'grasp', 'squeeze'), keypoints, strict=True):
            pose = decode_keypoints(generated, _hand, direction, enforce_joint_limits=True)
            error = float(pose['reconstruction_error_m'])
            stage = dict(ik_success=bool(pose['ik_success']),
                         joint_limits_valid=bool(pose['joint_limits_valid']),
                         error_m=error if np.isfinite(error) else None)
            row['stages'][name] = stage
            usable = stage['ik_success']
            if name == 'squeeze':
                # C builds its own squeeze control. Keep the model fit as a diagnostic.
                palm_error = float(pose['palm_registration_error_m'])
                stage.update(optimizer_success=bool(pose['optimizer_success']),
                             palm_registration_error_m=palm_error if np.isfinite(palm_error) else None)
                usable = (stage['optimizer_success'] and stage['error_m'] is not None
                          and stage['palm_registration_error_m'] is not None)
            if not usable or not stage['joint_limits_valid']:
                row['reason'] = 'ik_or_joint_limits'
            if name == 'grasp':
                grasp = world_hand_pose(pose, world_from_input_R=rotation, world_from_input_t=origin,
                                        official_from_decoded_R=_hand.spec['official_from_grasp_rotation'])
        if 'reason' in row:
            grasp = None
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
        row.update(status='UNKNOWN', reason=str(error))
        grasp = None
    return identity, row, grasp


def _decode_admitted(job, *, policy=FINITE_CONTROLS):
    import numpy as np
    from scipy.spatial.transform import Rotation
    from DexGrasp.geometry.inverse_kinematics import decode_keypoints
    from DexGrasp.geometry.frames import world_hand_pose
    from DexGrasp.data.generation.floating.init.stage_admission import admit

    identity, keypoints, direction, rotation, origin = job
    row = {'status': 'INVALID', 'stages': {}}
    native = np.full((3, 29), np.nan)
    frame = np.asarray(_hand.spec['official_from_grasp_rotation'])
    grasp = None
    if policy == FINITE_CONTROLS and np.shape(keypoints) != (3, 21, 3):
        row.update(status='UNKNOWN', reason='missing_or_malformed_three_frames',
                   admission_policy=policy, admission_reasons=['native_nonfinite'])
        return identity, row, None
    for index, (name, generated) in enumerate(zip(('pregrasp', 'grasp', 'squeeze'), keypoints, strict=True)):
        stage = row['stages'][name] = {}
        try:
            pose = decode_keypoints(generated, _hand, direction,
                                    enforce_joint_limits=name != "squeeze" or policy != FINITE_CONTROLS)
            stage.update({k: bool(pose[k]) for k in ('ik_success', 'optimizer_success', 'joint_limits_valid')})
            for field in ('reconstruction_error_m', 'palm_registration_error_m'):
                value = float(pose[field])
                stage[field] = value if np.isfinite(value) else None
            stage['error_m'] = stage['reconstruction_error_m']  # Existing record field.
            quat = Rotation.from_matrix(pose['R'] @ frame.T).as_quat(scalar_first=True)
            native[index] = np.r_[pose['t'], quat, pose['q']]
            if name == 'grasp':
                grasp = world_hand_pose(pose, world_from_input_R=rotation, world_from_input_t=origin,
                                        official_from_decoded_R=frame)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
            stage['error'] = str(error)
            row.update(status='UNKNOWN', reason=str(error))
    gate = admit(list(row['stages'].values()), native, _hand.lower, _hand.upper, policy)
    row.update(admission_policy=gate['admission_policy'], admission_reasons=gate['admission_reasons'])
    if policy == FINITE_CONTROLS:
        row['diagnostic_flags'] = gate['diagnostic_flags']
        if not gate['executable']:
            row['status'] = 'UNKNOWN'
            row.setdefault('reason', 'missing_or_nonfinite_controls')
    elif not np.isfinite(keypoints).all():
        row.update(status='INVALID', reason='nonfinite_keypoints')
    if not gate['executable'] or 'reason' in row:
        row.setdefault('reason', 'ik_or_joint_limits')
        grasp = None
    return identity, row, grasp


def create_pool(workers, hand_assets):
    """One long-lived pool per GPU worker. No CUDA state or lock FDs are inherited."""
    return ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn'),
                               initializer=_initialize, initargs=(hand_assets,))


def decode_batch(pool, ids, keypoints, directions, rotation, origin, *, admission_policy=None):
    if admission_policy is None:
        admission_policy = FINITE_CONTROLS
    if admission_policy not in (LEGACY, SQUEEZE_DIAGNOSTIC, FINITE_CONTROLS):
        raise ValueError(f'Unknown IK admission policy: {admission_policy}')
    decode = _decode if admission_policy == LEGACY else partial(_decode_admitted, policy=admission_policy)
    jobs = ((cid, keys, direction, rotation, origin)
            for cid, keys, direction in zip(ids, keypoints, directions, strict=True))
    # map preserves source order including INVALID/UNKNOWN attempts.
    return pool.map(decode, jobs)
