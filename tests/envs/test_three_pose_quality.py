import math
import unittest
from unittest.mock import patch

import numpy as np
import warp as wp

from DexGrasp.envs.dexonomy.stages.floating_force_ramp import observe_boundary
from DexGrasp.envs.dexonomy.stages.three_pose_control import three_pose_controls
from DexGrasp.envs.dexonomy.physics.warp_force_ramp import observe


class ThreePoseQualityTest(unittest.TestCase):
    def test_control_targets(self):
        poses = np.zeros((3, 29))
        poses[:, 3] = 1
        poses[:, 0] = [0, .2, .25]
        targets = three_pose_controls(poses)
        self.assertEqual(targets.shape, (25, 29))
        np.testing.assert_allclose(targets[19], poses[1])
        np.testing.assert_allclose(targets[24], poses[2])
        np.testing.assert_allclose(targets[0, 0], .01)

    def test_fixed_force_keeps_simulation_error_distinct_from_failed_grasp(self):
        from DexGrasp.envs.dexonomy.stages.three_pose_eval import evaluate_endpoints

        poses = np.zeros((3, 29))
        samples = [('unstable', 'scene', poses), ('unknown', 'scene', poses)]
        with patch('DexGrasp.envs.dexonomy.stages.three_pose_eval.EndpointBatcher') as factory:
            batcher = factory.return_value
            batcher.push.return_value = {
                'results': [dict(source_name='unstable', success=False,
                                 metrics={'direction_results': [{'passes': False}]})],
                'groups': [],
            }
            batcher.flush.return_value = {
                'results': [dict(source_name='unknown', success=False,
                                 metrics={'type': 'simulation_error', 'error': 'nonfinite',
                                          'directions': [1, 2]})],
                'groups': [],
            }
            result, _ = evaluate_endpoints(samples, {}, 'six_direction_stability/v1', 12)
            batcher.release_execution.assert_called_once()
        self.assertIs(result['unstable']['passes'], False)
        self.assertIsNone(result['unknown']['passes'])
        self.assertEqual(result['unknown']['status'], 'UNKNOWN')
        self.assertEqual(result['unknown']['error'], 'nonfinite')
        self.assertEqual(result['unknown']['affected_directions'], [1, 2])

    def test_latches_first_observation_and_handles_quaternion_sign(self):
        expected = np.zeros((4,7), dtype=np.float32)
        expected[:,3] = 1
        poses = expected.copy()
        poses[0,0] = .021
        poses[1,3] = -1
        poses[2,3:5] = [math.cos(math.radians(10.00001)/2), math.sin(math.radians(10.00001)/2)]
        with wp.ScopedDevice("cpu"):
            active = wp.ones(4,dtype=int)
            retired = wp.zeros(4,dtype=int)
            errors = wp.array([0,0,0,1],dtype=int)
            starts = wp.zeros(4,dtype=int)
            refs = wp.array(expected,dtype=float)
            qpos = wp.array(poses,dtype=float)
            step = wp.zeros(4,dtype=int)
            reason = wp.zeros(4,dtype=int)
            for tick in (0,5,1000):
                clock = wp.array([tick],dtype=int)
                wp.launch(observe,4,inputs=[clock,active,retired,errors,starts,refs,qpos,step,reason])
            self.assertEqual(reason.numpy().tolist(), [1,4,2,-1])
            self.assertEqual(step.numpy().tolist(), [0,1000,0,0])
            self.assertEqual(observe_boundary(0,.021,0).trigger, 'TRANSLATION')
