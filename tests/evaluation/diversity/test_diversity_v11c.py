"""Check metre-based palm translation across unequal mesh scales."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from DexGrasp.evaluation.diversity import (
    FeatureConfig, V1_C_NAME, V1_1_C_NAME, evaluate_pair_features,
    v1c_features_from_v1a, v11c_features_from_v1a,
)
from DexGrasp.evaluation.diversity.__main__ import main


class V11CTests(unittest.TestCase):
    def test_archive_conversion_undoes_each_rows_original_radius(self):
        cfg = FeatureConfig()
        xyz_m = np.array([[.12, .02, -.04], [.12, .02, -.04], [0., -.07, .01]])
        radius_m = np.array([.03, .16, .08])
        base = np.zeros((3, 75))
        base[:, :3] = np.sqrt(cfg.w_t) * xyz_m / (cfg.eta_t * radius_m[:, None])
        base[:, [4, 74]] = np.sqrt([cfg.w_R, cfg.w_h]) * np.array([[1, 0], [0, 3], [0, 1]])
        depths = np.array([.01, .02, .04])
        weights = (2., .04, .3, 100.)
        old = v1c_features_from_v1a(base, depths, weights)
        new = v11c_features_from_v1a(base, depths, radius_m, weights)
        np.testing.assert_array_equal(old[:, 3:], new[:, 3:])
        np.testing.assert_allclose(new[:, :3], np.sqrt(2.) * xyz_m, rtol=4e-15)
        self.assertGreater(np.linalg.norm(old[0, :3] - old[1, :3]), 1.)
        np.testing.assert_allclose(old[:, :3], np.sqrt(2.) * xyz_m / (cfg.eta_t * radius_m[:, None]))
        i, j = np.triu_indices(3, 1)
        translation_q = (-np.expm1(-2 * np.sum((xyz_m[i] - xyz_m[j]) ** 2, axis=1))).mean()
        result = evaluate_pair_features(new, metric=V1_1_C_NAME)
        self.assertAlmostEqual(result['scores']['translation']['Q'], translation_q, places=14)
        self.assertEqual(result['total_B'], 3)
        self.assertNotAlmostEqual(translation_q, evaluate_pair_features(old, metric=V1_C_NAME)['scores']['translation']['Q'])

    def test_cli_reports_canonical_profile_for_weighted_76d_cache(self):
        rng = np.random.default_rng(43)
        z = v11c_features_from_v1a(rng.normal(size=(9, 75)), rng.random(9), rng.uniform(.01, .16, 9),
                                    weights=(2., .04, .3, 100.))
        with tempfile.TemporaryDirectory() as tmp:
            feature_path = Path(tmp) / 'z.npy'
            np.save(feature_path, z)
            output = io.StringIO()
            with redirect_stdout(output):
                main(['--features', str(feature_path), '--metric', 'diversity-V1.1C', '--mode', 'sample',
                      '--num-pairs', '211', '--seed', '26', '--batch-size', '16'])
        report = json.loads(output.getvalue())
        reference = evaluate_pair_features(z, metric=V1_1_C_NAME, mode='sample', num_pairs=211, seed=26,
                                           batch_size=16)
        self.assertEqual(report['metric_name'], V1_1_C_NAME)
        self.assertEqual(report['scores'], reference['scores'])
        with self.assertRaisesRegex(ValueError, '76'):
            evaluate_pair_features(z[:, :75], metric=V1_1_C_NAME)

    def test_archive_conversion_rejects_missing_nonfinite_or_misaligned_radii(self):
        for radii in (None, .05, [.05], [[.05], [.2]], [0., .2], [-.1, .2], [np.inf, .2]):
            with self.subTest(radii=radii), self.assertRaisesRegex(ValueError, 'radius'):
                v11c_features_from_v1a(np.zeros((2, 75)), [.02, .03], radii, weights=(1., 1., 1., 1.))


if __name__ == '__main__':
    unittest.main()
