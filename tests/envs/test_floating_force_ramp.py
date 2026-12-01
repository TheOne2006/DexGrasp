import math
import unittest

import numpy as np

from DexGrasp.envs.dexonomy.stages.floating_force_ramp import (
    AXIS_ORDER,
    fixed_force_directions,
    observe_boundary,
    softmin_score,
)


class FloatingForceRampTest(unittest.TestCase):
    def test_fixed_axes_require_an_aligned_object(self):
        expected = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]
        np.testing.assert_array_equal(fixed_force_directions([1, 0, 0, 0]), expected)
        np.testing.assert_array_equal(fixed_force_directions([-1, 0, 0, 0]), expected)
        half = math.sqrt(0.5)
        with self.assertRaises(ValueError):
            fixed_force_directions([half, 0, 0, half])

    def test_first_observed_crossing_and_limit(self):
        self.assertIsNone(observe_boundary(0, 0.019, math.radians(9)))
        start = observe_boundary(0, 0.02, 0)
        self.assertEqual((start.load_mg, start.trigger), (0, "TRANSLATION"))
        rotation_hit = observe_boundary(5, 0, math.radians(10))
        self.assertEqual((rotation_hit.load_mg, rotation_hit.trigger), (0.08, "ROTATION"))
        self.assertEqual(observe_boundary(5, 0.02, math.radians(10)).trigger, "BOTH")
        self.assertEqual(observe_boundary(1000, 0.02, 0).status, "CROSSED")
        censored = observe_boundary(1000, 0, 0)
        self.assertEqual((censored.status, censored.load_mg), ("RIGHT_CENSORED", 16))
        with self.assertRaises(ValueError):
            observe_boundary(4, 0.02, 0)

    def test_invalid_direction_keeps_candidate_score_unknown(self):
        invalid = observe_boundary(5, math.nan, 0)
        self.assertEqual((invalid.status, invalid.load_mg), ("UNKNOWN", None))
        failure = observe_boundary(3, 0, 0, error="solver_error")
        self.assertEqual((failure.status, failure.step, failure.error), ("UNKNOWN", 3, "solver_error"))
        results = dict.fromkeys(AXIS_ORDER, observe_boundary(1000, 0, 0))
        self.assertEqual(softmin_score(results), 16)
        results["+X"] = observe_boundary(0, 0.02, 0)
        self.assertAlmostEqual(softmin_score(results), -2 * math.log((1 + 5 * math.exp(-8)) / 6))
        results["-Z"] = failure
        self.assertIsNone(softmin_score(results))
        del results["-Z"]
        with self.assertRaises(ValueError):
            softmin_score(results)
