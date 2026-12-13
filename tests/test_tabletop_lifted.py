import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from DexGrasp.data.tabletop_lifted import lifted_indices, object_labels


class LiftedTests(unittest.TestCase):
    def setUp(self):
        self.controls = np.zeros((4, 3, 29))
        self.controls[:, :, 3] = 1
        self.controls[:, 2, 7] = 7
        self.inputs = dict(id=np.array(list("abcd")), refined_controls=self.controls)
        self.rows = [dict(id=k, lift=dict(status=s), refine=dict(status="PASS"))
                     for k, s in zip("abcd", ["LIFTED", "INVALID", "FAILED", "LIFTED"])]
        self.rows[0]["ramp"] = dict(score=0)

    def test_keep_low_and_missing_scores(self):
        self.rows[1]["lift"] = None
        self.controls[1] = np.nan
        np.testing.assert_array_equal(lifted_indices(self.rows, self.inputs), [0, 3])

    def test_invalid_lift(self):
        self.controls[0, 2, 7] = np.nan
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            lifted_indices(self.rows, self.inputs)

    def test_duplicate(self):
        self.rows[1]["id"] = self.inputs["id"][1] = "a"
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            lifted_indices(self.rows, self.inputs)

    def test_world_to_object(self):
        hand = SimpleNamespace(spec=dict(joint_order=list(range(22)),
                                         official_from_grasp_rotation=np.diag([1, -1, -1])))
        s = np.sqrt(.5)
        scene = dict(stage_order=["pregrasp", "grasp", "squeeze"],
                     control_frame="world_xyz_wxyz_radians", hand_spec_joint_order=list(range(22)),
                     native_to_spec_indices=list(range(22)), world_from_object_pose=[1, 0, 0, s, 0, s, 0])
        self.controls[:, 1, :3] = [1, 0, -2]
        self.controls[:, 2, 3:7] = [0, 1, 0, 0]

        def depth(r, t):
            np.testing.assert_allclose(t[:, 0], 2)
            np.testing.assert_allclose(r[:, 0, 2], -1)
            return np.full(4, .01)

        with patch("DexGrasp.data.tabletop_lifted.batched_fk", return_value=np.zeros((12, 21, 3))):
            labels = object_labels(hand, scene, self.controls, depth)
        np.testing.assert_allclose(labels["grasp_direction_cmd"][:, 0], -1)
        np.testing.assert_allclose(labels["q"][:, 2, 0], 7)
        np.testing.assert_allclose(labels["h32"], .01)
        self.assertEqual(labels["keypoints_gt"].shape, (4, 3, 21, 3))


if __name__ == "__main__":
    unittest.main()
