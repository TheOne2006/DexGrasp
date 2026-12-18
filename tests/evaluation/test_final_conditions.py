import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from DexGrasp.artifacts import sha256
from DexGrasp.evaluation.final_conditions import select_candidates, summarize_candidates, write_plan


class FinalConditions(unittest.TestCase):
    def test_tiny_preserves_full_conditions_and_rejects_inventory_drift(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "test"
            config.mkdir()
            (config / "final_conditions.json").write_text('{"h32_ranges_mm":[[1,2],[3,4],[5,6]]}')
            objects, hashes = [], {}
            for source, quota in (("DGN_5k", 107), ("objaverse_5k", 93)):
                path = root / source / "valid_split/test.json"
                path.parent.mkdir(parents=True)
                ids = [f"id-{i:03}" for i in range(quota + 1)]
                path.write_text(json.dumps(ids))
                hashes[source] = sha256(path)
                objects.extend(dict(source=source, object_id=i) for i in ids[1:])
            manifest = dict(objects=objects, official_test_sha256=hashes)
            (config / "tiny_test.json").write_text(json.dumps(manifest))
            with patch("DexGrasp.evaluation.final_conditions.files", return_value=root):
                write_plan(root, root / "full.npz", seed=123)
                write_plan(root, root / "tiny.npz", seed=123, subset="tiny")
                with np.load(root / "full.npz") as full, np.load(root / "tiny.npz") as tiny:
                    index = tiny["full_object_index"]
                    self.assertEqual(len(index), 200)
                    for key in ("source", "object_id", "dirs", "h32", "pool_seed", "random_id"):
                        np.testing.assert_array_equal(tiny[key], full[key][index])
                path.write_text(json.dumps(ids + ["extra"]))
                with self.assertRaisesRegex(ValueError, "official inventory changed"):
                    write_plan(root, root / "invalid.npz", seed=123, subset="tiny")

    def test_shared_pool_and_original_budget(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for source in ("DGN_5k", "objaverse_5k"):
                split = root / source / "valid_split/test.json"
                split.parent.mkdir(parents=True)
                split.write_text('["test-object"]')
            plan, scores, selected = (root / f for f in ("plan.npz", "scores.npy", "selection.npz"))
            config = root / "depth.json"
            config.write_text('{"h32_ranges_mm":[[1,2],[3,4],[5,6]]}')
            write_plan(root, plan, seed=123, config=config)
            with np.load(plan) as data:
                np.testing.assert_allclose(np.linalg.norm(data["dirs"], axis=-1), 1, atol=1e-6)
                depths = 1000 * data["h32"].reshape(2, 3, 12)
                for i, (low, high) in enumerate(data["h32_ranges_mm"]):
                    self.assertTrue(np.all((low <= depths[:, i]) & (depths[:, i] <= high)))
            np.save(scores, np.broadcast_to(np.arange(100.), (2, 36, 100)))
            select_candidates(plan, scores, selected)
            with np.load(selected) as data:
                top = data["top_id"].reshape(-1, 10)
                random = data["random_id"].reshape(-1, 10)
                self.assertTrue(np.all(top == np.arange(99, 89, -1)))
                self.assertTrue(np.all(np.diff(np.sort(random), axis=1) > 0))
            rows = []
            for i, (r, t) in enumerate(zip(random, top)):
                for j in np.union1d(r, t):
                    ok = j == 99
                    rows.append(dict(sample_index=i, candidate_index=int(j), physical_success=bool(ok),
                                     status="success" if ok else "failure"))
            report = dict(schema="dexgrasp-physics-result/v1", protocol="tabletop-noslip0/v2",
                          selection_sha256=sha256(selected), results=rows)
            path = root / "physics.json"
            path.write_text(json.dumps(report))
            metrics = summarize_candidates(selected, [path])
            self.assertEqual(metrics["top10_gsr"]["rate"], 0.1)
            self.assertEqual(metrics["top10_osr_at_10"]["rate"], 1.0)
            self.assertEqual(metrics["top1_gsr"]["rate"], 1.0)
            self.assertEqual(metrics["random10_gsr"]["success"], int((random == 99).sum()))
            self.assertEqual(metrics["random10_osr_at_10"]["total"], 72)
            # Historical v2 remains readable, but cannot be pooled with v4.
            report["protocol"] = "tabletop-noslip0/v4"
            v4 = root / "physics-v4.json"
            v4.write_text(json.dumps(report))
            self.assertEqual(summarize_candidates(selected, [v4])["protocol"], "tabletop-noslip0/v4")
            with self.assertRaisesRegex(ValueError, "one physics protocol"):
                summarize_candidates(selected, [path, v4])
            closed = root / "closed.json"
            closed.write_text(json.dumps(dict(report, grasp_control="closed")))
            self.assertEqual(summarize_candidates(selected, [closed])["grasp_control"], "closed")
            with self.assertRaisesRegex(ValueError, "one grasp control mode"):
                summarize_candidates(selected, [v4, closed])
            rows.pop()  # Top-1 of the final condition has no replay verdict.
            path.write_text(json.dumps(report))
            metrics = summarize_candidates(selected, [path])
            self.assertIsNone(metrics["top1_gsr"]["rate"])
            self.assertEqual(metrics["top10_osr_at_10"]["missing"], 1)
