"""Replay the same pending inputs at a smaller physical batch after capacity errors."""
import gc

from DexGrasp.envs.dexonomy.physics.mujoco_warp_env import MuJoCoWarpAllocationError, release_warp_scene_memory


def capacity_batches(inputs, limit, execute, device='cuda:0'):
    import torch
    offset = 0
    while offset < len(inputs):
        chunk = inputs[offset:offset+limit]
        try:
            result = execute(chunk)
        except RuntimeError as exc:
            memory = isinstance(exc, torch.OutOfMemoryError) or any(
                token in str(exc).lower() for token in ('cuda_error_out_of_memory','cuda error: out of memory'))
            if len(chunk) <= 1 or not (memory or isinstance(exc, MuJoCoWarpAllocationError)):
                raise
        else:
            yield chunk, result
            offset += len(chunk)
            continue
        # Release the exception/traceback before freeing the previous workspace.
        gc.collect()
        release_warp_scene_memory(device)
        torch.cuda.empty_cache()
        limit = max(1,len(chunk)//2)
