"""Scene budget, sealing and recovery at the pre-physics boundary."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from DexGrasp.data.generation.tabletop_t1.records import allocation, groups, save_refined, load_refined
from DexGrasp.data.generation.tabletop_t1.selection import expand, seal_scene, read_pose, selected_inputs, score_pose
from DexGrasp.models.tabletop_selector import select_five


class FiveChoiceTest(unittest.TestCase):
    def setUp(self):
        self.task = dict(dataset="DGN_5k", object_id="object", split="train", scale_code="008", scale=.08,
                         poses=[dict(official_pose_index=i, scene_sha256=str(i)) for i in (2, 0, 1)])
        self.poses = groups(self.task, 800)
        self.identity = {"model": "fixture"}

    def fixture(self, pose, slots):
        draws = expand(slots)
        data, _ = allocation(draws)
        valid = np.ones(len(draws), bool)
        valid[:5] = False
        logits = np.tile([0., 3., 3., 2., 1.], len(slots))
        logits[~valid] = np.nan
        data.update(logit=logits, score=-logits, valid=valid, ik_valid=valid,
                    generation_valid=np.ones(len(draws), bool), winners=select_five(logits, valid),
                    seconds=np.zeros(3), native_to_spec=np.arange(22))
        data["direct_controls"][valid] = 1
        data["keypoints"][valid] = 2
        return data

    def test_scoring_fault_only_excludes_affected_draw(self):
        from types import SimpleNamespace
        class BrokenScore:
            device = SimpleNamespace(type="cpu")
            def score(self, cloud, controls, pose, order, hand, valid):
                if (controls[:, 0, 0] == 2).any():
                    raise FloatingPointError("unrepresentable row")
                n = len(valid)
                return dict(valid=valid, logit=controls[:, 0, 0], score=np.ones(n),
                            fk=np.zeros((n, 21, 3)), wrist=np.zeros((n, 3)))
        data = dict(id=np.arange(5), ik_valid=np.ones(5, bool), direct_controls=np.zeros((5, 3, 29)))
        data["direct_controls"][:, 0, 0] = np.arange(5)
        out = score_pose(BrokenScore(), {}, data, None, None, None)
        np.testing.assert_array_equal(out["valid"], [True, True, False, True, True])
        self.assertTrue(np.isnan(out["logit"][2]))
        self.assertEqual(select_five(out["logit"], out["valid"]).tolist(), [4])

    def test_budget_replay_after_interruption_and_corruption(self):
        ids = [r for _, slots in self.poses for r in expand(slots)]
        self.assertEqual(len(set(r["id"] for r in ids)), 4000)
        self.assertEqual(len(set(r["noise_seed"] for r in ids)), 4000)
        for _, slots in self.poses:
            self.assertEqual(slots, expand(slots)[::5])
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp)/"selection"
            built = []
            def build(p, slots):
                built.append(p["official_pose_index"])
                if len(built) == 2:
                    raise RuntimeError("interrupted")
                return self.fixture(p, slots)
            with self.assertRaises(RuntimeError):
                seal_scene(dest, self.identity, self.poses, build)
            self.assertFalse((dest/"COMMIT.json").exists())
            result = seal_scene(dest, self.identity, self.poses, build)
            self.assertEqual(built, [0, 1, 1, 2])
            receipt, _ = result
            self.assertEqual((receipt["generated"], receipt["slots"], receipt["selected"]), (4000, 800, 797))
            self.assertEqual(seal_scene(dest, self.identity, self.poses, self.fail), result)
            pose, slots = self.poses[0]
            key = dict(self.identity, pose=0, scene_sha256="0")
            data = read_pose(dest/"pose000.npz", key, slots)
            arrays, rows, order = selected_inputs(slots, data)
            self.assertIsNone(rows[0]["selected_id"])
            self.assertIsNone(rows[0]["refine"])
            self.assertTrue(np.isnan(arrays["direct_controls"][0]).all())
            self.assertEqual(rows[1]["selected_index"], 1)
            self.assertEqual(rows[1]["selected_id"], expand(slots)[6]["id"])
            self.assertEqual(int(arrays["noise_seed"][1]), expand(slots)[6]["noise_seed"])
            resume = Path(temp)/"pose000.refined.npz"
            save_refined(resume, key, arrays, rows, {}, order)
            self.assertEqual(load_refined(resume, key, slots)[1], rows)
            (dest/"pose000.npz").write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError, "corrupt"):
                seal_scene(dest, self.identity, self.poses, self.fail)
            (dest/"COMMIT.json").unlink()
            with self.assertRaisesRegex(ValueError, "Physics evidence"):
                seal_scene(dest, self.identity, self.poses, self.fail)
