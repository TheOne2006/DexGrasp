"""Pipeline generation on the guarded device with grasp-frame IK on its existing CPU pool."""
from concurrent.futures import FIRST_COMPLETED, wait
import time

import numpy as np

from DexGrasp.evaluation.tiny_gpu import solve_grasp_chunk
from DexGrasp.models.tabletop_selector import select_five
from .records import allocation, encode
from .selection import expand, generate, score_pose

POLICY = "tabletop-top1-of-five/v2"
MAX_CANDIDATES = 1000
CHUNK_SIZE = 16
# Cap outstanding CPU payloads to two full generation batches.
MAX_PENDING_CHUNKS = 2 * ((MAX_CANDIDATES + CHUNK_SIZE - 1) // CHUNK_SIZE)


def busy_seconds(chunks):
    total = end = 0.
    for _, start, stop in sorted(chunks, key=lambda x: x[1]):
        total += max(0., stop - max(end, start))
        end = max(stop, end)
    return total


class GraspQueue:
    def __init__(self, pool, capacity):
        self.pool = pool
        self.capacity = capacity
        self.pending = {}

    def collect(self, ready):
        for future in ready:
            data, indices = self.pending.pop(future)
            controls, diagnostics, start, end = future.result()
            data["direct_controls"][indices, 1] = controls
            data["ik_diagnostics"][indices, 1] = diagnostics
            data["ik_valid"][indices] = np.isfinite(controls).all(axis=1)
            data["ik_chunks"].append((len(indices), start, end))

    def submit(self, data, indices):
        finite = np.isfinite(data["keypoints"][indices]).all(axis=(1, 2, 3))
        data["generation_valid"][indices] = finite
        indices = indices[finite]
        for offset in range(0, len(indices), CHUNK_SIZE):
            ix = indices[offset:offset + CHUNK_SIZE]
            if len(self.pending) >= self.capacity:
                self.collect(wait(self.pending, return_when=FIRST_COMPLETED).done)
            future = self.pool.submit(solve_grasp_chunk, data["keypoints"][ix, 1], data["direction"][ix],
                                      data["native_to_spec"].tolist(), data["world_from_object"])
            self.pending[future] = data, ix
            data["ik_frame_attempted"][ix, 1] = True

    def drain_pose(self, data):
        self.collect([f for f, (owner, _) in self.pending.items() if owner is data])

    def close(self):
        # Never release the scene lock while a child still owns an in-flight work item.
        for future in self.pending:
            future.cancel()
        if self.pending:
            wait(self.pending)
        self.pending.clear()


def build_many(runtime, poses, prepare):
    """Look ahead one pose, keeping independent clouds, direction ordering and seals."""
    queue = GraspQueue(runtime.pool, MAX_PENDING_CHUNKS)
    previous = None

    def finish(pid, data, cloud):
        queue.drain_pose(data)
        start = time.monotonic()
        data.update(score_pose(runtime.selector, cloud, data, data["world_from_object"],
                               data["native_to_spec"], runtime.hand))
        data["winners"] = select_five(data["logit"], data["valid"])
        data["seconds"] = np.array([busy_seconds(data["generation_batches"]), busy_seconds(data["ik_chunks"]),
                                    time.monotonic() - start])
        for key in ("generation_batches", "ik_chunks"):
            data[key] = np.asarray(data[key], dtype=np.float64).reshape(-1, 3)
        data.update(cloud)
        return pid, data

    try:
        for pose, slots in poses:
            cloud, object_pose, names, order, limit = prepare(pose)
            if not 1 <= limit <= MAX_CANDIDATES:
                raise ValueError("Grasp-only generation capacity must be between 1 and 1000")
            draws = expand(slots)
            data, _ = allocation(draws)
            del data["projected_grasp"], data["refined_controls"]
            data.update(world_from_object=np.asarray(object_pose), native_to_spec=np.asarray(order),
                        joint_names=np.asarray(names), init_candidate_limit=np.array(limit),
                        score_batch_limit=np.array(256), generation_batches=[], ik_chunks=[],
                        generation_valid=np.zeros(len(draws), bool), ik_valid=np.zeros(len(draws), bool),
                        ik_frame_attempted=np.zeros((len(draws), 3), bool))
            errors = generate(runtime.model, cloud, data, limit, lambda ix: queue.submit(data, ix),
                              data["generation_batches"])
            data["generation_errors"] = np.array(encode(errors))
            current = pose["official_pose_index"], data, cloud
            if previous is not None:
                yield finish(*previous)
            previous = current
        if previous is not None:
            yield finish(*previous)
    finally:
        queue.close()
