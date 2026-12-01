"""Exercise the public commands against a detached generation attempt on CPU."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from DexGrasp.data.generation.jobs import module_environment


class AttemptCommands(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.attempt = self.root / "attempt"
        self.attempt.mkdir()
        self.checkpoint = self.root / "separate-checkpoint"
        tag = "t00-g000-e00-family"
        job = self.checkpoint / "jobs" / tag
        job.mkdir(parents=True)
        seed = self.root / "seed.npy"
        np.save(seed, {})
        scene = "object_scale005"
        data = {"tmpl_name": "family", "template_source": str(seed), "audit_init_hard_all": True,
                "grasp_qpos": np.array([0.0])}
        np.save(job / "init.npy", {
            "counts": {scene: 1}, "target": 1, "entries": [{"id": "first", "scene_id": scene, "data": data}],
            "ledger": [{"round": 0, "scenes": [scene], "status": "PASS"}],
        })
        np.save(job / "refine.npy", {"entries": [], "labels": [{"id": "first", "success": False,
                                                                "metrics": {}}]})
        np.save(job / "eval.npy", {"results": []})
        np.save(job / "feedback.npy", {"lineage": []})
        self.state = {
            "schema": "floating-night/v2", "completed": [tag], "planned_jobs": 2,
            "rows": [{"init": 1, "refined": 0, "stable": 0, "feedback": 0, "init_wall_s": 2.5,
                      "refine_wall_s": 1.0, "eval_wall_s": 0.0, "prepare_s": 0.5}],
            "feedback_seen_ids": [], "family_archive": {},
            "template_buffer": {"tmpl_name": ["family"], "hand_path": [str(seed)], "n_evo": [0]},
        }
        np.save(self.checkpoint / "state.npy", self.state)
        self.config = {"worker": "worker.py", "checkpoint_root": str(self.checkpoint),
                       "source": "/retired/source", "python": "/retired/python", "family_capacity": 1}

    def invoke(self, action, *, ok=True):
        (self.attempt / "command.json").write_text(json.dumps({"config": self.config}))
        result = subprocess.run(
            [sys.executable, "-m", "DexGrasp.data.generation", action, str(self.attempt)],
            cwd=self.root, env={**module_environment(), "CUDA_VISIBLE_DEVICES": ""}, text=True,
            capture_output=True,
        )
        if ok:
            self.assertEqual(result.returncode, 0, result.stderr)
            return json.loads(result.stdout)
        self.assertNotEqual(result.returncode, 0)
        return result

    def test_stats_and_verify_from_current_and_historical_receipts(self):
        for worker in ("worker.py", "night_worker.py"):
            with self.subTest(worker=worker):
                self.config["worker"] = worker
                stats = self.invoke("stats")
                self.assertEqual(stats, json.loads((self.attempt / "progress-stats.json").read_text()))
                self.assertEqual(stats["completion"], "PARTIAL")
                self.assertEqual(stats["completed_jobs"], 1)
                self.assertEqual(stats["totals"]["init_wall_s"], 2.5)
                report = self.invoke("verify")
                self.assertEqual(report, json.loads((self.attempt / "verification.json").read_text()))
                self.assertEqual(report["status"], "PASS")
                self.assertEqual(report["totals"]["init"], 1)
                self.assertEqual(report["active_distribution"], {"family": 1})
                stages = json.loads((self.attempt / "verification.stages.json").read_text())
                self.assertEqual(stages["attempted_scenes"], 1)

    def test_relocated_rank_uses_its_own_checkpoint(self):
        runs = self.root / "runs"
        runs.mkdir()
        self.attempt = self.attempt.rename(runs / "offline")
        self.config.update(output_root="/retired/rank", checkpoint_root="/retired/rank/separate-checkpoint")
        self.assertEqual(self.invoke("stats")["checkpoint_root"], str(self.checkpoint))
        self.assertEqual(self.invoke("verify")["status"], "PASS")

    def test_failed_verification_replaces_previous_result_and_rejects_other_workers(self):
        self.invoke("verify")
        self.state["feedback_seen_ids"] = ["unrecorded"]
        np.save(self.checkpoint / "state.npy", self.state)
        self.invoke("verify", ok=False)
        failed = json.loads((self.attempt / "verification.json").read_text())
        self.assertEqual(failed["status"], "FAIL")
        self.assertIn(["feedback_committed_ids"], failed["bad"])
        self.config["worker"] = "prediction_worker.py"
        for action in ("stats", "verify"):
            self.assertIn("grouped generation attempt", self.invoke(action, ok=False).stderr)
