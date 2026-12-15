"""Decode sampled keypoints with calibrated hand IK and palm-depth geometry."""
import json
from pathlib import Path
from DexGrasp.artifacts import recorded_path, sha256, new_output
import time
import h5py
import numpy as np
from DexGrasp.geometry.frames import STAGE_ORDER
from DexGrasp.data.hdf5 import check_stage_order
from DexGrasp.data.splits import text
from DexGrasp.data.prepare import scene_meshes
from DexGrasp.geometry.hand import URDFHand
from DexGrasp.geometry.inverse_kinematics import decode_keypoints, reconstruction_metrics
from DexGrasp.geometry.direction import official_wrist_definition, raw_anchor_direction_error
from DexGrasp.geometry.mesh import measure_palm_gap
from DexGrasp.geometry.palm_depth import PalmSurfaceDepth


def decode_stages(keypoints, hand, direction, depth_mesh, requested_depth, *, tolerance_m, max_nfev, order=STAGE_ORDER):
    stages = {}
    for name, points in zip(order, keypoints, strict=True):
        try:
            decoded = decode_keypoints(points, hand, direction, enforce_joint_limits=name != "squeeze",
                                       tolerance_m=tolerance_m, max_nfev=max_nfev)
            fit = reconstruction_metrics(points, decoded['reconstructed_keypoints'])
            decoded.update(fit_5mm=fit['fit_success'], max_keypoint_error_mm=fit['max_keypoint_error_mm'])
            stages[name] = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in decoded.items()}
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            stages[name] = dict(ik_success=False, fit_5mm=False, joint_limits_valid=False, error=str(exc))
    grasp = stages['grasp']
    raw_angle = raw_anchor_direction_error(keypoints[order.index('grasp')], hand, direction)
    result = dict(stages=stages, ik_success=all(s['ik_success'] for s in stages.values()),
                  joint_limits_valid=all(s['joint_limits_valid'] for s in stages.values()),
                  direction_error_deg=grasp.get('direction_error_deg'), raw_direction_error_deg=raw_angle,
                  palm_gap_valid=False)
    if 'R' in grasp:
        official = np.asarray(grasp['R']) @ np.asarray(hand.spec['official_from_grasp_rotation']).T
        depth = float(depth_mesh.measure(official, grasp['t']))
        if np.isfinite(depth):
            result.update(palm_gap_valid=True, measured_h32_m=depth, palm_gap_error_m=abs(depth-requested_depth))
    if order == ('grasp',):
        result.pop('stages')
        result.update(grasp)
    return result


def decode_file(samples, output, *, tolerance_m=0.003, max_nfev=100):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    with h5py.File(samples, 'r') as f:
        paired = f.attrs.get('schema') == 'dexgrasp-samples-v2'
        if paired:
            single = f.attrs.get('target') == 'grasp'
            order = ('grasp',) if single else STAGE_ORDER
            if single:
                if json.loads(f.attrs['stage_order']) != ['grasp']:
                    raise ValueError('invalid grasp-only stage order')
            else:
                check_stage_order(f.attrs.get('stage_order'))
            conditioning = json.loads(f.attrs['conditioning']) if 'conditioning' in f.attrs else None
            if f['K'].shape[2:] != ((21, 3) if single else (3, 21, 3)):
                raise ValueError('invalid three-stage sample dimensions')
        elif f.attrs.get('schema') != 'dexgrasp-samples-v1':
            raise ValueError('invalid sample file')
        root = recorded_path(f.attrs['dataset_root'])
        hand = URDFHand(root/'hand/hand_spec.json')
        if paired:
            hand.spec['direction_condition'] = official_wrist_definition(hand.spec)
        if sha256(hand.spec_path) != f.attrs['hand_spec_sha256'] or sha256(hand.urdf_path) != f.attrs['hand_urdf_sha256']:
            raise ValueError('hand calibration changed since sampling')
        scenes = {}
        for path in (root/'scenes').glob('*.json'):
            scene = json.loads(path.read_text())
            scenes[(scene['scene_id'], scene.get('view_id'))] = scene
        # A failed decode never publishes a truncated candidate set as a completed run.
        with new_output(output) as temporary, temporary.open('w') as stream:
            cached_key, target = None, None
            for i in range(len(f['K'])):
                key = (text(f['scene_id'][i]), text(f['view_id'][i]))
                if key != cached_key:
                    scene = scenes.get(key) or scenes[(key[0], None)]
                    if paired:
                        target = PalmSurfaceDepth(*scene_meshes(root, scene, target_only=True), scale=1.)
                    else:
                        target, _ = scene_meshes(root, scene)
                    cached_key = key
                for j, keypoints in enumerate(f['K'][i]):
                    started = time.perf_counter()
                    row = dict(sample_index=i, candidate_index=j, scene_id=key[0], view_id=key[1],
                               model_variant=text(f.attrs.get('model_variant', 'full')),
                               palm_gap_conditioned=bool(f.attrs.get('palm_gap_conditioned', True)),
                               direction_conditioned=bool(f.attrs.get('direction_conditioned', True)),
                               grasp_id=text(f['grasp_id'][i]),
                               physical_success=None, collision_free=None)
                    if paired:
                        label = float(f['h32_gt'][i, 0])
                        command = float(f['h32_cmd'][i, 0]) if row['palm_gap_conditioned'] else None
                        row.update(h32_gt_m=label, requested_h32_m=command, direction_projected=False)
                        if conditioning is not None:
                            row['conditioning'] = conditioning
                        row.update(decode_stages(keypoints[None] if single else keypoints, hand, f['d'][i], target, label if command is None else command,
                                                 tolerance_m=tolerance_m, max_nfev=max_nfev, order=order))
                    else:
                        row['requested_palm_gap_m'] = float(f['h'][i, 0])
                        try:
                            decoded = decode_keypoints(keypoints, hand, f['d'][i], enforce_joint_limits=True,
                                                       tolerance_m=tolerance_m, max_nfev=max_nfev)
                            gap = measure_palm_gap(*target, decoded['R'], decoded['t'], hand.spec['palm'])
                            row.update({k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in decoded.items()})
                            row.update(palm_gap_valid=gap['valid'], measured_palm_gap_m=gap['h'],
                                       palm_gap_error_m=abs(gap['h']-row['requested_palm_gap_m']) if gap['valid'] else None,
                                       palm_hit_ratio=gap['hit_ratio'], palm_gap_invalid_reason=gap['reason'])
                        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                            row.update(ik_success=False, joint_limits_valid=False, palm_gap_valid=False, error=str(exc))
                    row['decode_seconds'] = time.perf_counter()-started
                    stream.write(json.dumps(row, allow_nan=False)+'\n')
    return dict(output=str(output), physical_success_evaluated=False)
