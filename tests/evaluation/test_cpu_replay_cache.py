import tempfile
import unittest
from unittest.mock import patch

from DexGrasp.evaluation.prediction_eval import _evaluate_group
from DexGrasp.evaluation.replay_cache import ReplayCache


class CpuReplayCacheTest(unittest.TestCase):
    def test_completed_verdicts_survive_retry_and_changed_inputs_miss(self):
        with tempfile.TemporaryDirectory() as root:
            request = dict(protocol="floating", hand_xml="hand", joint_names=["joint"])
            row = dict(sample_index=3, candidate_index=1, scene="scene", grasp=1)
            index = [(5, row)]
            host = (object(), {}, "model1", "scene1")
            with patch("DexGrasp.evaluation.prediction_eval._replay_host", return_value=host) as scene, \
                 patch("DexGrasp.evaluation.prediction_eval.candidate_data", return_value={}), \
                 patch("DexGrasp.evaluation.prediction_eval.floating_cpu") as run:
                job = (request, index, "cpu", 6, root, "source1")
                run.side_effect = RuntimeError("simulation interrupted")
                self.assertEqual(_evaluate_group(job)[1][0]["status"], "simulation_error")
                run.side_effect = None
                run.return_value = {"passes": False, "direction_results": []}
                original = _evaluate_group(job)
                self.assertEqual(original[2], 0)
                recovered = _evaluate_group(job)
                self.assertEqual(recovered[:2], original[:2])
                self.assertEqual(recovered[2], 1)
                row["grasp"] = 2
                self.assertEqual(_evaluate_group(job)[2], 0)
                scene.return_value = (host[0], {}, "model2", "scene1")
                self.assertEqual(_evaluate_group(job)[2], 0)
                self.assertEqual(_evaluate_group((*job[:-1], "source2"))[2], 0)
                self.assertEqual(run.call_count, 5)

    def test_corrupt_result_is_detected(self):
        with tempfile.TemporaryDirectory() as root:
            cache = ReplayCache(root, "scene")
            try:
                cache.put("key", {"status": "success", "physical_success": True})
                with cache.db:
                    cache.db.execute("UPDATE outcomes SET payload=?", ("{}",))
                with self.assertRaisesRegex(ValueError, "checksum"):
                    cache.get("key")
            finally:
                cache.close()
