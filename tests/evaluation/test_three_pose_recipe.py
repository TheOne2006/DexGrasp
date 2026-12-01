import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from DexGrasp.envs.dexonomy.stages import floating_force_ramp as ramp
from DexGrasp.evaluation.replay_recipe import load_config


class ThreePoseRecipeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.path = root / "run.json"

        def reference(name, data):
            target = root / name
            target.write_text(json.dumps(data))
            return {"path": name, "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}

        identity = {"dataset": "fixture", "object_id": "box", "scale_code": "005"}
        native = {"hand_name": "sharpa_v2", "physics_profile": "native"}
        self.config = {
            "schema": "grasp-pipeline/v1",
            "task": {"objects": reference("roster.json", {"cases": [identity]})},
            "assets": {
                "objects": reference("catalog.json", {"scenes": [dict(identity, scene="scene.npy", mesh="box.obj")]}),
                "hand": {"id": "sharpa_v2_right", "native_asset_root": "assets", "native_template_dir": "templates"},
                "native_recipe": reference("recipe.json", {
                    "refine_config": dict(native, asset_root=str(root / "assets"), init_tmpl_dir=str(root / "templates")),
                    "eval_config": native, "families": ["fixture"],
                }),
            },
            "output": {"controls": ["pregrasp", "grasp", "squeeze"], "store_curves": False, "directory": "output"},
            "sampling": {"directions": "native_template", "resample": False, "sample_h": False,
                         "seed": 42, "directions_per_scene": 1, "samples_per_direction": 1},
            "execution": {"backend": "mjwarp", "gpu_lock_dir": "locks", "devices": [0], "cpu_threads_per_worker": 1,
                          "scenes_per_group": 1, "batch_size": {"init_candidates": 1, "ik_microbatch_candidates": 1,
                                                                "refine_candidates_max": 1, "eval_direction_worlds_max": 6}},
            "pipeline": {
                "init": {"method": "dexonomy", "surface_samples": 1, "inplane_samples": 1},
                "refine": {"method": "dexonomy_c", "template_count": 1},
                "control": {"protocol": "model_eval_three_endpoints_v1", "pregrasp_to_grasp_s": .4,
                            "grasp_to_squeeze_s": .1, "control_update_s": .02, "squeeze_hold_before_eval_s": 0.},
                "eval": {"protocol": "six_direction_stability/v1", "mode": "stability"},
            },
        }

    def load(self):
        self.path.write_text(json.dumps(self.config))
        return load_config(self.path)

    def test_stability_and_current_ramp_protocols(self):
        config, scenes, recipe = self.load()
        self.assertEqual(config["pipeline"]["eval"]["mode"], "stability")
        self.assertEqual(scenes[0]["scene"], str(self.path.parent / "scene.npy"))
        self.assertEqual(recipe["eval_config"]["physics_profile"], "native")

        options = {
            "protocol": ramp.PROTOCOL_VERSION, "mode": "quality", "score": "softmin_equal_t2_v1",
            "physics_dt_s": ramp.PHYSICS_DT_S, "sample_every_steps": ramp.SAMPLE_EVERY_STEPS,
            "seconds_to_mg": ramp.SECONDS_TO_MG, "limit_mg": ramp.LIMIT_MG,
            "translation_threshold_m": ramp.TRANSLATION_THRESHOLD_M, "rotation_threshold_deg": 10.,
            "rotation_metric": "shortest_rotation", "force_axes": "fixed_object_xyz",
            "gravity_m_s2": ramp.GRAVITY_M_S2, "axis_order": list(ramp.AXIS_ORDER),
        }
        self.config["pipeline"]["eval"] = options
        self.assertEqual(self.load()[0]["pipeline"]["eval"], options)
        options["axis_order"].reverse()
        with self.assertRaisesRegex(ValueError, "Ramp configuration"):
            self.load()

    def test_modified_assets_and_wrong_controller_are_rejected(self):
        self.config["pipeline"]["control"]["control_update_s"] = .01
        with self.assertRaisesRegex(ValueError, "Controller timings"):
            self.load()
        self.config["pipeline"]["control"]["control_update_s"] = .02
        (self.path.parent / "recipe.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Asset digest"):
            self.load()
