"""Formal grasp-frame palm-to-surface h32 measurements for native Dexonomy records."""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache

import numpy as np

# The module is shared with dexgrasp.geometry.palm_depth in the network package.
from ._palm_depth import PalmSurfaceDepth


def _scaled_target(path, scale):
    import trimesh

    mesh = trimesh.load(str(path), force="mesh", process=False)
    if len(mesh.faces) == 0:
        raise ValueError(f"Empty h32 target mesh: {path}")
    return PalmSurfaceDepth(mesh.vertices, mesh.faces, scale)


class H32Evaluator:
    """Reuse target meshes across record batches within an evaluation."""

    def __init__(self):
        self._target = lru_cache(maxsize=8)(_scaled_target)

    def measure_records(self, records):
        """Return unsigned grasp-frame h32 distances in metres, in input order."""
        values = np.empty(len(records), dtype=np.float64)
        grouped = defaultdict(list)
        for i, record in enumerate(records):
            grouped[record.mesh_path, tuple(record.scale)].append(i)
        for (path, scale), indices in grouped.items():
            mesh = self._target(path, scale)
            # Bound the candidate-triangle scratch arrays of the exact query.
            for start in range(0, len(indices), 8):
                ids = indices[start:start + 8]
                batch = [records[i] for i in ids]
                world_to_object = np.stack([r.object_rotation.T for r in batch])
                rotation = world_to_object @ np.stack([r.root_rotation for r in batch])
                offset = np.stack([r.root_translation - r.object_translation for r in batch])
                translation = np.einsum("nij,nj->ni", world_to_object, offset)
                values[ids] = mesh.measure(rotation, translation)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("h32 must be finite and nonnegative")
        return values


def h32_from_records(records):
    """Measure h32 for a single batch. Use H32Evaluator to share meshes across batches."""
    return H32Evaluator().measure_records(records)
