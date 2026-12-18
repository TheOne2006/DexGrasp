"""Software tests for the released Clear60 baseline; no GPU or private model data."""
import importlib.util
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts/2026-12-18/clutter_clear"
CLUTTER = REPO / "scripts/2026-12-13/clutter"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Clear60Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict(os.environ, {"V2": "/unused"}), patch.object(sys, "path", [str(CLUTTER), *sys.path]):
            cls.policy = load("clear_policy_test", SCRIPTS / "policy27.py")
        cls.metrics = load("clear_metrics_test", SCRIPTS / "summarize.py")

    def test_all_policies_preserve_original_slots(self):
        active = np.array([True, False, True, False, True])
        p = self.policy
        np.testing.assert_array_equal(p.plan("Visibility", active, [.4, 0, .8, 0, .8], 42), [2])
        np.testing.assert_array_equal(p.plan("E2-Max", active, None, 42), [0, 2, 4])
        np.testing.assert_array_equal(p.plan("Random", active, None, 42), p.plan("Random", active, None, 42))
        with self.assertRaises(ValueError):
            p.plan("Random", np.zeros(3, dtype=bool), None, 1)

    def test_e2_max_mean_and_ties(self):
        slots = np.array([4, 2, 0])
        scores = np.zeros((3, 100), dtype=np.float32)
        scores[0, 11] = 1.
        scores[1, :10] = .9
        scores[2, :10] = .9
        self.assertEqual(self.policy.choose("E2-Max", slots, scores), (4, 11))
        self.assertEqual(self.policy.choose("E2-Mean10", slots, scores), (0, 0))
        scores[0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.policy.choose("E2-Max", slots, scores)

    def test_unknown_and_drop_are_not_success(self):
        steps = [
            dict(step=0, status="success", removed=1, fallen=[2], remaining=1,
                 targets=3, wrong=True, multi=False),
            dict(step=1, status="unknown", removed=None, fallen=[], remaining=1,
                 targets=1, wrong=False, multi=False),
        ]
        case = dict(n=3, attempts=2, scene_id=123, recipe="natural", arm="E2-Max", unknown=True)
        rows = list(self.metrics.case_rows(dict(case=case, steps=steps)))
        for r in rows:
            self.assertEqual((r["attempts"], r["ok"], r["unknown"], r["fallen"], r["cleared"]), (2, 1, 1, 1, 0))
        self.assertEqual([r["budget"] for r in rows], ["N", "1.5N", "2N", "3N"])
