"""Common evaluator for three native endpoints, from a model or a generator."""
import numpy as np

from .eval_floating_ramp import evaluate_quality
from .eval_force_closure_warp_mixed import MixedForceClosureBatcher, _Candidate
from .floating_force_ramp import PROTOCOL_VERSION
from .three_pose_control import three_pose_controls


class EndpointBatcher(MixedForceClosureBatcher):
    def _prepare(self, candidate, source_name):
        env = self.environments[candidate['scene_path']][1]
        endpoints = candidate['endpoints']
        return _Candidate(candidate, source_name, env, np.asarray(env.get_active_obj_pose()).copy(),
                          endpoints[0], three_pose_controls(endpoints))


def evaluate_endpoints(inputs, cfg, protocol, world_limit):
    if not inputs:
        return {}, 0
    paths = list(dict.fromkeys(path for _, path, _ in inputs))
    batcher = EndpointBatcher(cfg, world_limit, scene_paths=paths)
    try:
        if protocol == PROTOCOL_VERSION:
            return evaluate_quality(inputs, batcher, world_limit)
        if protocol != 'six_direction_stability/v1':
            raise ValueError(f"Unknown three-pose evaluation protocol: {protocol}")
        data = [dict(scene_path=path, endpoints=q, pipeline_stage='stability_candidate',
                     pregrasp_qpos=q[0:1], grasp_qpos=q[1:2], squeeze_qpos=q[2:3])
                for _, path, q in inputs]
        report = batcher.push(data, source_names=[key for key, _, _ in inputs])
        tail = batcher.flush()
        rows = {}
        for result in report['results'] + tail['results']:
            metrics = result['metrics']
            if metrics.get('type') == 'simulation_error':
                rows[result['source_name']] = dict(status='UNKNOWN', passes=None, score=None,
                                                   directions=None, error=metrics['error'],
                                                   affected_directions=metrics.get('directions'))
            else:
                rows[result['source_name']] = dict(passes=result['success'], score=None,
                                                   directions=metrics['direction_results'])
        work = sum(g['launched_world_mj_steps'] for g in report['groups'] + tail['groups']
                   if 'launched_world_mj_steps' in g)
        return rows, work
    finally:
        batcher.release_execution()
