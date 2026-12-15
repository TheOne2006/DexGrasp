import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from DexGrasp.data.generation.floating.init import candidate_ik
from DexGrasp.data.generation.floating.init.stage_admission import FINITE_CONTROLS, SQUEEZE_DIAGNOSTIC
from DexGrasp.evaluation import tiny_gpu, tiny_ik


class FiniteControlsTest(unittest.TestCase):
    def setUp(self):
        self.hand = SimpleNamespace(spec={'official_from_grasp_rotation': np.eye(3)},
                                    lower=-np.ones(22), upper=np.ones(22))
        self.keys = np.zeros((3, 21, 3))
        self.d = np.ones(3)
        self.pose = dict(ik_success=False, optimizer_success=False, joint_limits_valid=False,
                         reconstruction_error_m=.02, palm_registration_error_m=.01,
                         R=np.eye(3), t=np.zeros(3), q=np.full(22, 1.01))

    def production(self, poses, policy=FINITE_CONTROLS):
        pool = SimpleNamespace(map=map)
        with patch.object(candidate_ik, '_hand', self.hand, create=True), patch(
                'DexGrasp.geometry.inverse_kinematics.decode_keypoints', side_effect=poses) as solve:
            result, = candidate_ik.decode_batch(pool, ['one'], [self.keys], [self.d],
                                                np.eye(3), np.zeros(3), admission_policy=policy)
        expected = [True, True, policy not in (None, FINITE_CONTROLS)] if poses else []
        self.assertEqual([c.kwargs['enforce_joint_limits'] for c in solve.call_args_list], expected)
        return result[1:]

    def tiny(self, poses):
        with patch.object(tiny_ik, 'decode_keypoints', side_effect=poses) as solve:
            values = tiny_ik.solve_finite_candidate((self.keys, self.d, list(range(22)),
                                                     np.array([0, 0, 0, 1, 0, 0, 0])), self.hand)
        expected = [True, True, False] if poses else []
        self.assertEqual([c.kwargs['enforce_joint_limits'] for c in solve.call_args_list], expected)
        return values

    def test_diagnostics_do_not_prevent_finite_controls(self):
        poses = [self.pose] * 3
        row, grasp = self.production(poses)
        self.assertIsNotNone(grasp)
        self.assertEqual(row['admission_policy'], FINITE_CONTROLS)
        self.assertEqual(row['admission_reasons'], [])
        self.assertIn('native_joint_limits_invalid', row['diagnostic_flags'])
        self.assertFalse(row['stages']['squeeze']['optimizer_success'])
        self.assertIsNone(self.production(poses, SQUEEZE_DIAGNOSTIC)[1])
        self.assertIsNotNone(self.production(poses, None)[1])
        ends, diag, ok = self.tiny(poses)
        self.assertTrue(ok)
        np.testing.assert_allclose(ends[:, 7:], 1.01)
        np.testing.assert_allclose(diag[:, 2:], [[.02, .01]] * 3)

    def test_missing_and_nonfinite_controls_in_each_stage(self):
        for index in range(3):
            for bad in (ValueError('degenerate palm'), dict(self.pose, q=np.full(22, np.nan))):
                with self.subTest(index=index, bad=type(bad).__name__):
                    poses = [self.pose] * 3
                    poses[index] = bad
                    row, grasp = self.production(poses)
                    self.assertIsNone(grasp)
                    self.assertEqual(row['status'], 'UNKNOWN')
                    self.assertFalse(self.tiny(poses)[2])

    def test_missing_frame_and_nonfinite_diagnostic(self):
        poses = [dict(self.pose, reconstruction_error_m=np.nan)] * 3
        self.assertIsNotNone(self.production(poses)[1])
        self.assertTrue(self.tiny(poses)[2])
        self.keys = self.keys[:2]
        self.assertEqual(self.production([])[0]['status'], 'UNKNOWN')
        self.assertFalse(self.tiny([])[2])

    def test_floating_condition_keys(self):
        base = ('object_points', 'grasp_direction_cmd')
        cfg = SimpleNamespace(condition_keys=base, optional_grasp_conditions=False)
        self.assertEqual(tiny_gpu.condition_keys(cfg), base)
        cfg.condition_keys = (*base, 'h32')
        self.assertEqual(tiny_gpu.condition_keys(cfg), cfg.condition_keys)
        cfg.optional_grasp_conditions = True
        self.assertEqual(tiny_gpu.condition_keys(cfg), base)

    def test_tabletop_condition_keys(self):
        keys = ('object_points', 'grasp_direction_cmd', 'scene_points', 'scene_mask')
        self.assertEqual(tiny_gpu.condition_keys(SimpleNamespace(condition_keys=keys)), keys)
