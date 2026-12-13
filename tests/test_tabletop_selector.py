"""Selection and wrist-frame tests, without weights, simulation or CUDA."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from DexGrasp.models.tabletop_selector import TabletopSelector, grasp_geometry, select_five


class Hand:
    spec = {"official_from_grasp_rotation": np.eye(3)}


class SelectorTest(unittest.TestCase):
    def test_ties_empty_invalid(self):
        valid = np.ones(15, bool)
        valid[:5] = False
        valid[10] = False
        x = np.array([np.nan]*5+[1, 4, 4, 3, 1, 999, -1, -9, 1, 0])
        np.testing.assert_array_equal(select_five(x, valid), [-1, 6, 13])
        for a, b in [(x[:-1], valid[:-1]), (x, valid.astype(int)), (x, ~valid)]:
            with self.assertRaises(ValueError):
                select_five(a, b)

    def test_world_pose_and_native_order(self):
        q = np.zeros((5, 3, 29))
        q[:, :, 3] = 1
        q[:, 1, :3] = [2, 2, 2]
        q[:, 1, 7:] = np.arange(22)[::-1]
        q[1, 2, 7] = np.nan
        q[2, 0, 3] = 0
        mask = np.array([True, True, True, False, True])
        h = 2**-.5
        pose = np.array([2, 1, 2, h, h, 0, 0])
        def fake_fk(hand, joints):
            np.testing.assert_array_equal(joints, np.tile(np.arange(22), (2, 1)))
            return np.zeros((2, 21, 3))
        with patch("DexGrasp.models.tabletop_selector.batched_fk", fake_fk):
            fk, w, v = grasp_geometry(q, pose, list(reversed(range(22))), Hand(), mask)
        np.testing.assert_array_equal(v, [True, False, False, False, True])
        np.testing.assert_allclose(fk[0, 0], [0, 0, -1], atol=1e-7)
        np.testing.assert_allclose(w[0], [0, 1, 0], atol=1e-7)
        self.assertTrue(np.isnan(w[~v]).all() and np.isnan(fk[~v]).all())

    def test_no_valid_has_no_forward(self):
        selector = TabletopSelector.__new__(TabletopSelector)
        selector.device = torch.device("cpu")
        cloud = dict(object_points=np.zeros((1024, 3)), scene_points=np.zeros((2048, 3)),
                     scene_mask=np.arange(2048) < 512)
        q = np.full((5, 3, 29), np.nan)
        args = [cloud, q, [0, 0, 0, 1, 0, 0, 0], list(range(22)), Hand(), np.zeros(5, bool)]
        result = selector.score(*args)
        self.assertTrue(np.isnan(result["score"]).all() and np.isnan(result["logit"]).all())
        np.testing.assert_array_equal(select_five(result["logit"], result["valid"]), [-1])
        cloud["scene_mask"][:] = False
        with self.assertRaises(ValueError):
            selector.score(*args)


if __name__ == "__main__":
    unittest.main()
