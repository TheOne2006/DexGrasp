import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from DexGrasp.data.generation.tabletop_t1.records import (
    allocation, groups, load_refined, pose_lock, publish, save_refined, validate_pairs, verified)
from DexGrasp.data.generation.tabletop_t1.worker import checkpoint


class TestTabletopPairs(unittest.TestCase):
    def setUp(self):
        self.task = dict(dataset="DGN_5k", object_id="mock", split="train", scale=.08, scale_code="008",
                         poses=[dict(official_pose_index=i) for i in (4, 2, 1)])
        self.attempts = groups(self.task)[0][1]
        self.arrays, self.rows = allocation(self.attempts)

    def test_pose_round_robin_and_stable_draws(self):
        splits = groups(self.task)
        self.assertEqual([p["official_pose_index"] for p, _ in splits], [1,2,4])
        self.assertEqual([len(a) for _, a in splits], [67,67,66])
        flat = [a for _, group in splits for a in group]
        self.assertEqual(len({a["noise_seed"] for a in flat}),200)
        self.assertEqual(len({a["id"] for a in flat}),200)
        self.assertEqual(self.attempts, groups(dict(self.task,poses=self.task["poses"][::-1]))[0][1])
        with self.assertRaises(ValueError):
            groups(dict(self.task,split="test"))

    def test_labels_preserve_zero_and_missing(self):
        row = self.rows[0]
        self.arrays["refined_controls"][0] = 0
        row.update(refine={"status":"PASS"},lift={"status":"LIFTED"},
                   ramp=dict(score=0., directions={s+a:{"load_mg":0.} for s in ("+","-") for a in "XYZ"}))
        validate_pairs(self.arrays,self.rows)
        row["ramp"]["directions"].pop("+X")
        with self.assertRaises(ValueError):
            validate_pairs(self.arrays,self.rows)
        row["ramp"]["score"] = None
        validate_pairs(self.arrays,self.rows)
        row["lift"]["status"] = "FAILED"
        with self.assertRaises(ValueError):
            validate_pairs(self.arrays,self.rows)
        row.update(ramp=None, fixed=None)
        validate_pairs(self.arrays,self.rows)

    def test_resume_requires_matching_raw_inputs_and_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp)/"pose001"
            cp = target.with_suffix(".npz")
            identity = {"task":"fixture","pose":1}
            with pose_lock(target):
                save_refined(cp,identity,self.arrays,self.rows,{"gravity":False},[])
                data, rows, _, _ = load_refined(cp,identity,self.attempts)
                np.testing.assert_equal(data["direct_controls"],self.arrays["direct_controls"])
                with self.assertRaises(ValueError):
                    load_refined(cp,{"pose":2},self.attempts)
                publish(target,identity,{}, {}, data,rows)
                self.assertTrue(verified(target,identity,self.attempts))
                with self.assertRaises(ValueError):
                    verified(target,identity,self.attempts[::-1])
                (target/"rows.jsonl").write_text("corrupt")
                with self.assertRaises(ValueError):
                    verified(target,identity,self.attempts)

    def test_only_exact_accepted_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            weights = root/"step_005000.pt"
            weights.touch()
            receipt = root/"receipt"
            receipt.write_text(json.dumps(dict(status="PASS",step=4000)))
            with self.assertRaises(ValueError):
                checkpoint(receipt,weights)
