"""Durable replay inputs and bounded isolation at the physical batch boundary."""
import base64
import gzip
import json

import numpy as np

from .timing import stage
from .records import atomic_json, scene_key


class SceneInputError(ValueError):
    """The named scene's source files or native model could not be used."""


def pack(value):
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            return [pack(item) for item in value.tolist()]
        return dict(array=base64.b64encode(value.tobytes()).decode(), dtype=value.dtype.str,
                    shape=list(value.shape))
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: pack(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [pack(item) for item in value]
    if hasattr(value, 'detach'):
        return pack(value.detach().cpu().numpy())
    return value


def unpack(value):
    if isinstance(value, dict):
        if set(value) == {'array', 'dtype', 'shape'}:
            return np.frombuffer(base64.b64decode(value['array'], validate=True),
                                 dtype=np.dtype(value['dtype'])).reshape(value['shape']).copy()
        return {key: unpack(item) for key, item in value.items()}
    if isinstance(value, list):
        return [unpack(item) for item in value]
    return value


class Progress:
    def __init__(self, root, scene, identity):
        self.path = root/'progress'/(scene_key(scene)+'.json.gz')
        self.identity = identity
        self.scene = scene
        self.state = dict(run_identity=identity, scene_id=scene_key(scene), rows={}, seeds={}, axes={})
        if self.path.exists():
            with gzip.open(self.path, 'rt') as stream:
                self.state = json.load(stream)
            if (self.state['run_identity'], self.state['scene_id']) != (identity, scene_key(scene)):
                raise ValueError('Foreign progress checkpoint')

    @stage("progress_write")
    def save(self):
        atomic_json(self.path, self.state)


def isolate_batches(items, limit, execute, classify, reset, save, quarantine):
    """Persist completed chunks immediately. Recheck a failing singleton on fresh state."""
    def visit(chunk, replay=False):
        try:
            result = execute(chunk)
        except Exception as exc:
            diagnostic = classify(exc)
            if diagnostic is None:
                raise
        else:
            save(chunk, result)
            return
        reset()
        if len(chunk) > 1:
            middle = len(chunk) // 2
            visit(chunk[:middle])
            visit(chunk[middle:])
        elif not replay:
            visit(chunk, True)
        else:
            quarantine(chunk[0], diagnostic)

    for start in range(0, len(items), limit):
        visit(items[start:start + limit])


def simulation_fault(error):
    import torch
    from DexGrasp.envs.dexonomy.physics.mujoco_warp_env import MuJoCoWarpAllocationError
    from DexGrasp.envs.dexonomy.stages.simulation_isolation import RefinementNonfiniteError, EvaluationNonfiniteError
    if isinstance(error, (MuJoCoWarpAllocationError, RefinementNonfiniteError, EvaluationNonfiniteError,
                          torch.OutOfMemoryError)) or any(token in str(error).lower() for token in
                          ('cuda_error_out_of_memory', 'cuda error: out of memory', 'cuda error 2: out of memory')):
        return dict(type=type(error).__name__, message=str(error), diagnostics=pack(getattr(error, 'diagnostics', {})))
    return None
