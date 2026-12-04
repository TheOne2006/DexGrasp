"""Stable identities and independent random streams for a fixed scene budget."""
import hashlib
import json

import numpy as np


def seed_for(seed, *parts):
    payload = json.dumps([seed, *parts], ensure_ascii=False, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def samples(scene, sampling):
    scene_id = f"{scene['dataset']}/{scene['object_id']}/scale{scene['scale_code']}"
    if 'pool_round' in sampling:
        scene_id = f"{sampling['pool_mode']}/round{sampling['pool_round']}/{scene_id}"
    root = sampling['seed']
    for d in range(sampling['directions_per_scene']):
        vector = np.random.default_rng(seed_for(root, scene_id, 'direction', d)).normal(size=3)
        vector /= np.linalg.norm(vector)
        for c in range(sampling['samples_per_direction']):
            identity = f"{scene_id}/d{d:06d}/c{c:04d}"
            item = dict(id=identity, direction=vector.tolist() if sampling["directions"]=="uniform_sphere" else None,
                       noise_seed=seed_for(root, identity, 'noise'))
            if 'poses' in scene:
                index = d * sampling['samples_per_direction'] + c
                pose = (index + sampling.get('pool_round', 1) - 1) % len(scene['poses'])
                item['official_pose_index'] = scene['poses'][pose]['official_pose_index']
            yield item
