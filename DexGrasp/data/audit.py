"""Verify split isolation, calibration and the identity of every training shard."""
import json
from pathlib import Path
import numpy as np
from DexGrasp.geometry.frames import STAGE_ORDER
from DexGrasp.data.splits import SPLITS, text, contained
from DexGrasp.data.hdf5 import hdf5_dataset
from DexGrasp.artifacts import sha256


def official_test_objects(root):
    objects, digests = set(), {}
    for release in ('DGN_5k', 'objaverse_5k'):
        path = Path(root) / release / 'valid_split/test.json'
        ids = json.loads(path.read_text())
        if not isinstance(ids, list) or not ids or not all(isinstance(s, str) and s for s in ids):
            raise ValueError(f'invalid official test object list in {path}')
        objects.update(ids)
        digests[release] = sha256(path)
    return objects, digests


def audit_dataset(root, coord_scale_m=0.2, *, deep=True, dataset_format='data_v1', official_test_root=None):
    """Full split leakage audit. Deep mode validates every referenced grasp, not a sample."""
    root = Path(root).resolve()
    hand = None
    if deep:
        from DexGrasp.geometry.hand import URDFHand
        hand = URDFHand(root / 'hand/hand_spec.json')
    objects, scenes, references, grasp_ids = {}, {}, {}, {}
    counts, files = {}, {}
    scene_files = {}
    for split in SPLITS:
        ds = hdf5_dataset(dataset_format)(root, split, coord_scale_m, observation_cache_size=8)
        try:
            counts[split] = len(ds)
            for i, row in enumerate(ds.rows):
                f = ds._file(row['shard'])
                for group, keys in (('observations', ds.obs_keys), ('grasps', ds.grasp_fields.values())):
                    sizes = {len(f[f'{group}/{k}']) for k in keys}
                    if len(sizes) != 1:
                        raise ValueError(f'{group} dataset lengths disagree')
                if f['grasps/observation_index'].dtype != np.int64:
                    raise ValueError('observation_index must be int64')
                gi = row['grasp_index']
                oi = int(f['grasps/observation_index'][gi])
                if not 0 <= oi < len(f['observations/scene_id']):
                    raise ValueError('observation index out of bounds')
                oid = ds.object_id(f, oi)
                sid = text(f['observations/scene_id'][oi])
                gid = (sid, text(f['observations/view_id'][oi]), text(f['grasps'][ds.grasp_fields['grasp_id']][gi]))
                for mapping, key in ((objects, oid), (scenes, sid),
                                     (references, (row['shard'], gi))):
                    if key in mapping and mapping[key] != split:
                        raise ValueError(f'cross-split leakage: {key}')
                    mapping[key] = split
                if gid in grasp_ids:
                    raise ValueError(f'duplicate physical grasp identity: {gid}')
                grasp_ids[gid] = split
                if deep:
                    _, grasp = ds.raw(i)
                    source_squeeze = (dataset_format == 'data_v2' and f.attrs.get('source_protocol') == 'floating_fc'
                                      and f.attrs.get('squeeze_target_policy') == 'source_control')
                    tabletop_source = (dataset_format == 'data_v2'
                        and f.attrs.get('source_protocol') == 'tabletop-squeeze-relative/v1'
                        and f.attrs.get('squeeze_target_policy') == 'source_control'
                        and (root/'PUBLISHED.json').is_file()
                        and sha256(root/'manifest.json') == '7964404011552f15ec64ede585794e1bc665563a27b1410e2304fd9098d767a8')
                    for stage, (r, t, q, k) in enumerate(zip(grasp['R'].reshape(-1, 3, 3), grasp['t'].reshape(-1, 3),
                                          grasp['q'].reshape(-1, 22), grasp['K'].reshape(-1, 21, 3))):
                        outside = not hand.in_limits(q)
                        if source_squeeze and stage == STAGE_ORDER.index('squeeze'):
                            flags = f['grasps/squeeze_outside_static_limits']
                            if flags.dtype != np.bool_ or flags.shape != (len(f['grasps/q']),) or bool(flags[gi]) != outside:
                                raise ValueError('squeeze actuator-target limit flag disagrees with calibrated limits')
                        elif tabletop_source:
                            flags = f['grasps/outside_joint_limits']
                            flag_outside = not hand.in_limits(q, tolerance=1e-7)
                            if flags.dtype != np.bool_ or flags.shape != (len(f['grasps/q']), 3) or bool(flags[gi, stage]) != flag_outside:
                                raise ValueError('Tabletop source-control limit flag disagrees')
                        elif outside:
                            raise ValueError('joint angles outside calibrated hand limits')
                        if not np.allclose(hand.world_keypoints(r, t, q), k, atol=2e-6, rtol=1e-5):
                            raise ValueError('stored K disagrees with calibrated FK(R,t,q)')
                path = contained(root, row['shard'])
                if row['shard'] not in files:
                    stat = path.stat()
                    files[row['shard']] = {'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
                    if deep:
                        files[row['shard']]['sha256'] = sha256(path)
            if dataset_format == 'data_v2':
                for sid in ds._scene_objects:
                    path = contained(root/'scenes', sid + '.json')
                    scene_files[str(path.relative_to(root))] = sha256(path)
        finally:
            ds.close()
    identity = dict(schema_version=1, samples=counts, objects=len(objects), scenes=len(scenes),
                    hand_spec_sha256=sha256(root / 'hand/hand_spec.json'),
                    split_sha256={s: sha256(root / 'splits' / f'{s}.jsonl') for s in SPLITS},
                    shard_stats=files, deep=deep)
    if dataset_format == 'data_v2':
        identity.update(schema_version=2, stage_order=list(STAGE_ORDER), scene_object_files=scene_files)
    else:
        identity['sampling'] = 'full_mesh_area_uniform'
    if official_test_root:
        excluded, identity['official_test_sha256'] = official_test_objects(official_test_root)
        overlap = {oid for oid, split in objects.items() if split == 'train'} & excluded
        if overlap:
            raise ValueError(f'official test objects in training split: {sorted(overlap)[:5]}')
    return identity
