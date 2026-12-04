"""Atomically published, independently readable scene records."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False,
                      default=lambda x: x.item()).encode()


def sync_directory(path):
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.pending-', delete=False) as f:
        tmp = Path(f.name)
        try:
            if path.suffix == '.gz':
                with gzip.GzipFile(filename='', fileobj=f, mode='wb', mtime=0, compresslevel=3) as zipped:
                    zipped.write(encode(value))
            else:
                f.write(encode(value))
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
        sync_directory(path.parent)
    finally:
        tmp.unlink(missing_ok=True)


def scene_key(scene):
    fields = [scene['dataset'], scene['object_id'], scene['scale_code']]
    return hashlib.sha256(encode(fields)).hexdigest()


def scene_path(root, scene):
    return root/'scenes'/scene['dataset']/(scene_key(scene)+'.json.gz')


def read_scene(root, scene):
    with gzip.open(scene_path(root, scene), 'rt') as stream:
        value = json.load(stream)
    if any(value[k] != scene[k] for k in ('dataset','object_id','scale_code')):
        raise ValueError("Scene artifact identity mismatch")
    return value


def native_controls(record, scene):
    """Expose three one-row native trajectories to downstream controls adaptors."""
    import numpy as np
    if not record['controls']:
        raise ValueError("Candidate has no executable controls")
    if 'poses' in scene:
        from ..tabletop.scenes import pose_scenes
        scene, = [p for p in pose_scenes(scene) if p['official_pose_index']==record['official_pose_index']]
    result = dict(scene_path=scene['scene'], source_name=record['id'],
                  pipeline_stage='stability_candidate')
    for name in ('pregrasp', 'grasp', 'squeeze'):
        pose = np.asarray(record['controls'][name], dtype=np.float32)
        if pose.shape != (29,) or not np.isfinite(pose).all():
            raise ValueError("Invalid native control endpoint")
        result[name+'_qpos'] = pose[None]
    raw = np.load(scene['scene'], allow_pickle=True).item()
    obj = raw['scene'][raw['task']['obj_name']]
    result.update(obj_pose=np.asarray(obj['pose']).copy(), obj_scale=np.asarray(obj['scale']).copy(),
                  tmpl_name=record['template'], hand_name='sharpa_v2')
    return result
