"""Export decoded world-frame poses without importing training or simulation.

Three-stage candidates carry their own control targets. Single-frame candidates
require explicit pregrasp and squeeze controls. Object scale belongs to the scene.
"""
import hashlib
import json
import numpy as np
from DexGrasp.envs.sharpa_control import CONTROL_POLICY
from pathlib import Path
from DexGrasp.artifacts import sha256
from DexGrasp.geometry.frames import STAGE_ORDER, world_hand_pose
from DexGrasp.data.generation.floating.init.stage_admission import FINITE_CONTROLS


def finite_pose(pose):
    if not isinstance(pose, dict):
        return False
    try:
        for key, shape in (('R', (3, 3)), ('t', (3,)), ('q', (22,))):
            value = np.asarray(pose.get(key))
            if value.shape != shape or not np.isfinite(value).all():
                return False
    except (TypeError, ValueError):
        return False
    return True


def finite_control(control):
    if isinstance(control, list):
        return bool(control) and all(finite_pose(pose) for pose in control)
    return finite_pose(control)


def export_request(decoded, output, *, protocol, hand_xml, joint_names, scenes,
                   frame_transforms, controls=None, control_source=None, final_selection=None):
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
            stages = row['stages']
            if isinstance(stages, dict) and all(finite_pose(stages.get(stage)) for stage in STAGE_ORDER):
                transform = frame_transforms[row['scene_id']]
                item.update({stage: world_hand_pose(stages[stage], **transform) for stage in STAGE_ORDER})
            else:
                item['invalid_reason'] = 'missing_or_nonfinite_stage'
        elif not finite_pose(row):
            item['invalid_reason'] = 'missing_or_nonfinite_stage'
        else:
            supplied = controls.get(key, {})
            if isinstance(supplied, dict) and all(finite_control(supplied.get(stage))
                                                 for stage in ('pregrasp', 'squeeze')):
                item.update(grasp=world_hand_pose(row, **frame_transforms[row['scene_id']]),
                            pregrasp=supplied['pregrasp'], squeeze=supplied['squeeze'])
            else:
                item['invalid_reason'] = 'missing_or_nonfinite_stage'
        candidates.append(item)
    request = dict(schema='dexgrasp-physics/v1', control_policy=CONTROL_POLICY, protocol=protocol, frame='world', admission_policy=FINITE_CONTROLS,
                   units=dict(length='m', angle='rad'), hand_xml=str(hand_xml),
                   hand_pose_frame='official_hand_root', frame_transforms=frame_transforms,
                   joint_names=list(joint_names), control_source=control_source,
                   decoded_sha256=hashlib.sha256(source).hexdigest(), candidates=candidates)
    if final_selection is not None:
        request['selection_sha256'] = sha256(final_selection)
    with Path(output).open('x') as stream:
        json.dump(request, stream, allow_nan=False, indent=2)
    return request
