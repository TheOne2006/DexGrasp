"""Regression checks for the h32 block boundary, units and pair backend."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from DexGrasp.evaluation.diversity import evaluate_pair_features, FeatureConfig
from DexGrasp.evaluation.diversity._cuda import accumulate
from DexGrasp.evaluation.diversity.__main__ import main
from DexGrasp.evaluation.diversity.metrics import _sample_pairs
from DexGrasp.evaluation.diversity.v1c import V1_C_NAME, v1c_features_from_v1a


class V1CTests(unittest.TestCase):
    def test_units_and_reweighting_of_each_block(self):
        # Each nonzero hand50 coordinate is already scaled by sqrt(w_A).
        a = FeatureConfig()
        features = np.zeros((2, 75))
        features[1, [0, 5, 74]] = np.sqrt([a.w_t, a.w_R, a.w_h]) * [2, 3, 4]
        weighted = v1c_features_from_v1a(features, np.array([0.013, 0.033]),
                                         weights=(0.1, 0.02, 0.03, 700.))
        expected = np.array([0.4, 0.18, 0.48, 0.28])
        report = evaluate_pair_features(weighted, metric=V1_C_NAME)
        for block, energy in zip(('translation', 'rotation', 'hand', 'h32'), expected):
            self.assertAlmostEqual(report['scores'][block]['Q'], -np.expm1(-energy), places=14)
        self.assertAlmostEqual(report['dataset_diversity'], -np.expm1(-expected.sum()), places=14)
        with self.assertRaisesRegex(ValueError, 'shape'):
            evaluate_pair_features(weighted, metric="A")
        with self.assertRaisesRegex(ValueError, '76'):
            evaluate_pair_features(features, metric=V1_C_NAME)

    def test_sample_torch_and_feature_cli(self):
        rng = np.random.default_rng(231)
        z = v1c_features_from_v1a(
            rng.normal(0, .02, (15, 75)), rng.uniform(0, .2, 15), (.1, .15, .5, 25.))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'c.npy'
            np.save(path, z)
            output = io.StringIO()
            with redirect_stdout(output):
                main(['--features', str(path), '--metric', V1_C_NAME, '--mode', 'sample',
                      '--num-pairs', '791', '--seed', '53', '--batch-size', '16'])
        result = json.loads(output.getvalue())
        self.assertEqual(result['metric_name'], V1_C_NAME)
        batches = _sample_pairs(len(z), 791, 55, 53)
        count, mean, m2, _ = accumulate(z, batches, device='cpu', prefetch=True, include_h32=True)
        for idx, name in enumerate(('joint', 'translation', 'rotation', 'hand', 'h32')):
            self.assertAlmostEqual(mean[idx], result['scores'][name]['mu'], places=13)
            self.assertAlmostEqual(np.sqrt(m2[idx] / ((count-1) * count)),
                                   result['scores'][name]['pair_mc_standard_error'], places=13)

    def test_invalid_depth_shape_or_value_rejected(self):
        z = np.zeros((2, 75))
        for depths in ([np.nan, .1], [-.0001, 0], [[.01], [.02]], [.01]):
            with self.subTest(depths=depths), self.assertRaisesRegex(ValueError, 'h32'):
                v1c_features_from_v1a(z, depths, (1, 1, 1, 1))


if __name__ == '__main__':
    unittest.main()
