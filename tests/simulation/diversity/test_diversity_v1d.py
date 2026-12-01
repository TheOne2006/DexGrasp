"""V1-D frame, radial invariance, frozen-block and public entry-point regressions."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from DexGrasp.Evaluation.diversity import (
    FeatureConfig, V1_D_NAME, evaluate_pair_features, load_v1d_profile,
    v1c_features_from_v1a, v1d_features_from_v1a,
)
from DexGrasp.Evaluation.diversity.__main__ import main
from DexGrasp.Evaluation.diversity.v1d import PALM_CENTER_M, palm_to_object_directions


def archive(root, rotation, radii):
    cfg = FeatureConfig()
    result = np.zeros((len(root), 75))
    result[:, :3] = np.sqrt(cfg.w_t) * root / (cfg.eta_t * radii[:, None])
    result[:, 3:12] = (np.sqrt(cfg.w_R) * rotation / (math.sqrt(2) * cfg.theta0)).reshape(-1, 9)
    result[:, 12:] = np.arange(63)[None, :] * .001
    return result


class V1DTests(unittest.TestCase):
    def test_direction_uses_patch_center_and_discards_radial_length(self):
        rotation = np.repeat(np.eye(3)[None], 3, axis=0)
        palm = np.array([[.1, 0, 0], [.4, 0, 0], [-.1, 0, 0]])
        root = palm - np.asarray(PALM_CENTER_M)
        base = archive(root, rotation, np.array([.03, .16, .08]))
        result = v1d_features_from_v1a(base, np.zeros(3), [.03, .16, .08], (2, .03, .15, 200))
        np.testing.assert_allclose(result[:, :3], np.sqrt(2) * np.array([[-1, 0, 0], [-1, 0, 0], [1, 0, 0]]), atol=2e-15)
        report = evaluate_pair_features(result, metric=V1_D_NAME)
        self.assertNotIn("translation", report["scores"])
        self.assertAlmostEqual(report["scores"]["direction"]["Q"], 2 * (-np.expm1(-8)) / 3, places=14)

    def test_rotation_and_local_hand_are_preserved_under_roll(self):
        rotation = Rotation.from_euler("x", [[0], [180]], degrees=True).as_matrix()
        palm = np.array([[.2, 0, 0], [.2, 0, 0]])
        root = palm - rotation @ np.asarray(PALM_CENTER_M)
        radius = np.array([.1, .1])
        base = archive(root, rotation, radius)
        result = v1d_features_from_v1a(base, [.01, .01], radius)
        np.testing.assert_array_equal(result[:, 3:], v1c_features_from_v1a(base, [.01, .01])[:, 3:])
        np.testing.assert_allclose(result[0, :3], result[1, :3], atol=1e-15)
        scores = evaluate_pair_features(result, metric=V1_D_NAME)["scores"]
        self.assertAlmostEqual(scores["direction"]["Q"], 0)
        self.assertAlmostEqual(scores["hand"]["Q"], 0)
        self.assertGreater(scores["rotation"]["Q"], .1)

    def test_common_object_frame_rotation_preserves_direction_distances(self):
        root = np.array([[.1, .2, .3], [-.1, .3, .2]])
        rotation = Rotation.from_euler("xyz", [[.2, .3, .1], [.4, -.2, .5]]).as_matrix()
        change = Rotation.from_euler("xyz", [.8, -.4, .2]).as_matrix()
        before = palm_to_object_directions(root, rotation)
        after = palm_to_object_directions(root @ change.T, change @ rotation)
        np.testing.assert_allclose(after, before @ change.T, atol=3e-16)
        self.assertAlmostEqual(np.linalg.norm(after[0]-after[1]), np.linalg.norm(before[0]-before[1]))

    def test_degenerate_direction_and_invalid_geometry_are_rejected(self):
        rotation = np.eye(3)[None]
        with self.assertRaisesRegex(ValueError, "Undefined V1-D"):
            palm_to_object_directions(-np.asarray(PALM_CENTER_M)[None], rotation)
        with self.assertRaisesRegex(ValueError, "proper rotation"):
            palm_to_object_directions(np.ones((1, 3)), rotation * 2)
        base = archive(np.ones((1, 3)), rotation, np.ones(1))
        for radius in ([0], [-1], [np.nan], [[.1]]):
            with self.subTest(radius=radius), self.assertRaises(ValueError):
                v1d_features_from_v1a(base, [.1], radius)
        empty = v1d_features_from_v1a(np.empty((0, 75)), [], [])
        self.assertEqual(empty.shape, (0, 76))
        self.assertEqual(evaluate_pair_features(empty, metric=V1_D_NAME)["total_B"], 0)

    def test_public_defaults_and_legacy_cache_selection(self):
        from DexGrasp.Evaluation.diversity import DEFAULT_METRIC
        from unittest.mock import patch
        from DexGrasp.Evaluation.diversity import __main__ as cli

        self.assertEqual(DEFAULT_METRIC, V1_D_NAME)
        base = archive(np.array([[.2, 0, 0], [0, .2, 0]]),
                       np.repeat(np.eye(3)[None], 2, 0), np.ones(2))
        z = v1d_features_from_v1a(base, [.01, .02], np.ones(2))
        default = evaluate_pair_features(z)
        self.assertEqual(default['metric_name'], V1_D_NAME)
        self.assertEqual(default['scores'], evaluate_pair_features(z, metric="D")['scores'])
        self.assertEqual(evaluate_pair_features(base, metric="A")['feature_dimension'], 75)
        with self.assertRaisesRegex(ValueError, "metric='A'"):
            evaluate_pair_features(base)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "d.npy"
            np.save(path, z)
            for args in ([], ["--metric", "D"], ["--metric", V1_D_NAME]):
                output = io.StringIO()
                with redirect_stdout(output):
                    main(["--features", str(path), *args])
                self.assertEqual(json.loads(output.getvalue())['scores'], default['scores'])
            path = Path(directory) / "a.npy"
            np.save(path, base)
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["--features", str(path)])
            with redirect_stdout(io.StringIO()):
                main(["--features", str(path), "--metric", "A"])
        for extra, expected in (([], V1_D_NAME), (["--metric", "A"], "diversityV1-A")):
            with patch.object(cli, "evaluate_dataset", return_value={}) as call:
                with redirect_stdout(io.StringIO()):
                    main(["native", "--asset-root", "assets", *extra])
                self.assertEqual(call.call_args.kwargs["metric"], expected)

    def test_feature_cli_and_frozen_profile(self):
        profile = load_v1d_profile()
        self.assertEqual(profile["palm_center_local_m"], list(PALM_CENTER_M))
        from DexGrasp.geometry.palm_depth import PalmSurfaceDepth
        patch = PalmSurfaceDepth([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]], [1, 1, 1])
        np.testing.assert_allclose(patch.palm.mean(0), PALM_CENTER_M, atol=1e-16)
        shares = list(profile["reference"]["target_shares"].values())
        np.testing.assert_allclose(shares, [.1, .15, .5, .25])
        base = archive(np.array([[.2, 0, 0], [0, .2, 0]]), np.repeat(np.eye(3)[None], 2, 0), np.ones(2))
        z = v1d_features_from_v1a(base, [.01, .02], np.ones(2))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "features.npy"
            np.save(path, z)
            output = io.StringIO()
            with redirect_stdout(output):
                main(["--features", str(path), "--metric", V1_D_NAME, "--mode", "exact"])
        actual = json.loads(output.getvalue())
        self.assertEqual(actual["metric_name"], V1_D_NAME)
        self.assertAlmostEqual(actual["dataset_diversity"], -np.expm1(-np.square(z[0]-z[1]).sum()), places=14)


if __name__ == "__main__":
    unittest.main()
