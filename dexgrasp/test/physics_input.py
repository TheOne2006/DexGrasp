"""Export decoded world-frame poses without importing training or simulation.

Three-stage candidates carry their own control targets. Single-frame candidates
require explicit pregrasp and squeeze controls. Object scale belongs to the scene.
"""
import hashlib
import json
import numpy as np
from pathlib import Path
from ..models.config import STAGE_ORDER


def export_request(decoded, output, *, protocol, hand_xml, joint_names, scenes,
                   frame_transforms, controls=None, control_source=None):
    """scenes maps scene_id to trusted scene path; controls maps (sample,candidate).

    Each controls entry contains pregrasp and squeeze, each with R/t/q in world
    metres/radians. joint_names describes q in all three poses. Failed decodes
    remain in the denominator as invalid_input rows.
    """
    if protocol not in ('floating', 'tabletop'):
        raise ValueError('explicit floating or tabletop protocol required')
    if len(joint_names) != 22 or len(set(joint_names)) != 22:
        raise ValueError('22 unique joint names required')
    source = Path(decoded).read_bytes()
    rows = [json.loads(x) for x in source.splitlines() if x.strip()]
    staged = bool(rows) and 'stages' in rows[0]
    if any(('stages' in row) != staged for row in rows):
        raise ValueError('mixed single-frame and three-stage candidates')
    if staged:
        if controls is not None:
            raise ValueError('three-stage export uses the decoded model targets')
        control_source = 'generated_pregrasp_grasp_squeeze'
    elif controls is None or not control_source:
        raise ValueError('single-frame predictions require explicit controls and control_source')
    candidates, seen = [], set()
    for row in rows:
        key = row['sample_index'], row['candidate_index']
        if key in seen:
            raise ValueError('duplicate candidate identity')
        seen.add(key)
        item = dict(sample_index=key[0], candidate_index=key[1], scene=scenes[row['scene_id']])
        if staged:
            decoded_stages = row['stages']
            finite = all(np.asarray(decoded_stages.get(stage, {}).get(k, [])).shape == shape
                         and np.isfinite(decoded_stages[stage][k]).all()
                         for stage in STAGE_ORDER for k, shape in (('R', (3, 3)), ('t', (3,)), ('q', (22,))))
            if finite:
                transform = frame_transforms[row['scene_id']]
                item.update({stage: world_hand_pose(decoded_stages[stage], **transform) for stage in STAGE_ORDER})
            else:
                item['invalid_reason'] = 'missing_or_nonfinite_stage'
        elif row.get('ik_success') is not True or row.get('joint_limits_valid') is not True:
            item['invalid_reason'] = 'decode_or_joint_limits_failed'
        else:
            supplied = controls[key]
            item.update(grasp=world_hand_pose(row, **frame_transforms[row['scene_id']]),
                        pregrasp=supplied['pregrasp'], squeeze=supplied['squeeze'])
        candidates.append(item)
    request = dict(schema='dexgrasp-physics/v1', protocol=protocol, frame='world',
                   units=dict(length='m', angle='rad'), hand_xml=str(hand_xml),
                   hand_pose_frame='official_hand_root', frame_transforms=frame_transforms,
                   joint_names=list(joint_names), control_source=control_source,
                   decoded_sha256=hashlib.sha256(source).hexdigest(), candidates=candidates)
    with Path(output).open('x') as stream:
        json.dump(request, stream, allow_nan=False, indent=2)
    return request


def world_hand_pose(pose, *, world_from_input_R, world_from_input_t, official_from_decoded_R):
    """Undo hand-frame calibration and object-local coordinates exactly once.

    Input translations are already metric and object scale is already baked in.
    Controls supplied to export_request are separately defined in world/official
    hand coordinates, and are not transformed by this helper.
    """
    rotations = [np.asarray(x, float) for x in
                 (pose['R'], world_from_input_R, official_from_decoded_R)]
    for R in rotations:
        if (R.shape != (3, 3) or not np.isfinite(R).all()
                or not np.allclose(R.T@R, np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(R), 1, atol=1e-5)):
            raise ValueError('frame transforms must be proper rotations')
    R, W, A = rotations
    t, origin = np.asarray(pose['t'], float), np.asarray(world_from_input_t, float)
    if any(v.shape != (3,) or not np.isfinite(v).all() for v in (t, origin)):
        raise ValueError('finite metric translations required')
    return dict(R=(W@R@A.T).tolist(), t=(W@t+origin).tolist(), q=pose['q'])
