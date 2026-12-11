import unittest
from unittest.mock import patch

from DexGrasp.evaluation import tiny_physics as physics


class TinyRecoveryTest(unittest.TestCase):
    def test_directional_replay_preserves_results_and_counts_measured_failure(self):
        ramp = {axis: dict(status='RIGHT_CENSORED', step=1000, load_mg=16.) for axis in physics.AXIS_ORDER}
        ramp['-Y'] = dict(status='UNKNOWN', step=0, load_mg=None, error='nonfinite')
        samples = [('4/51', 'scene', None)]
        fixed = [{'passes': i != 0} for i in range(6)]
        with patch.object(physics, 'gpu_rows', side_effect=[
                {'4/51': {'directions': fixed}}, {'4/51': {'directions': ramp}}]), \
             patch('DexGrasp.data.generation.floating.worker.clear_device'), \
             patch.object(physics, 'native_direction', side_effect=FloatingPointError('invalid')) as recover:
            row = physics.evaluate_object(samples, {}, None, 12)['4/51']
        recover.assert_called_once_with(None, None, physics.PROTOCOL_VERSION, 3)
        self.assertFalse(row['fixed']['passes'])
        self.assertIsNone(row['ramp']['score'])
        self.assertEqual(row['ramp']['directions']['-Y']['gpu_error'], 'nonfinite')
        self.assertEqual(row['ramp']['directions']['+X']['backend'], 'gpu')

    def test_partial_fixed_verdict(self):
        self.assertIsNone(physics.fixed_verdict({'+X': {'passes': True}}))
        self.assertFalse(physics.fixed_verdict({'+X': {'passes': False}}))
        self.assertTrue(physics.fixed_verdict({k: {'passes': True} for k in physics.AXIS_ORDER}))
