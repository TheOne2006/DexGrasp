"""Resolve the official stable poses, retaining one task per object and scale."""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from DexGrasp.geometry.mesh import sample_observation


def bind_poses(scene, directory):
    poses = sorted(scene['poses'], key=lambda p: p['official_pose_index'])
    ids = [p['official_pose_index'] for p in poses]
    if not poses or any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != len(ids):
        raise ValueError('expected distinct official stable pose indices')
    bound = [dict(p, scene=str((directory / p['scene']).absolute())) for p in poses]
    if len(set(p['scene'] for p in bound)) != len(bound) or any(not p['scene_sha256'] for p in bound):
        raise ValueError('expected a distinct bound scene for each stable pose')
    scene['poses'] = bound


def pose_scenes(scene):
    shared = {k:v for k,v in scene.items() if k != 'poses'}
    return [dict(shared, **p) for p in scene['poses']] if 'poses' in scene else [scene]


def observation(target, raw, origin, rotation, half_width, rng):
    """Sample a square patch of the real support plane around the projected object."""
    plane, = [p for p in raw['scene'].values() if p['type'] == 'plane']
    pose = np.asarray(plane.get('pose', [0,0,0,1,0,0,0]))
    axes = Rotation.from_quat(pose[3:], scalar_first=True).as_matrix()
    normal = axes[:,2]
    center = origin - normal * np.dot(origin-pose[:3], normal)
    corners = np.array([[-1,-1],[1,-1],[1,1],[-1,1]]) * half_width
    local = ((center-origin) + corners @ axes[:,:2].T) @ rotation
    return sample_observation(target, (local, np.array([[0,1,2],[0,2,3]])), rng)
