"""Bind checkpoints to their source snapshot and immutable runtime options."""

from pathlib import Path
import tempfile
import unittest

from DexGrasp.data.generation.jobs.identity import token


class IdentityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.jobs = self.root / "DexGrasp/data/generation/jobs"
        self.jobs.mkdir(parents=True)
        self.driver = self.jobs / "worker.py"
        for name in ("worker", "schedule", "templates", "inventory", "identity", "capacity_policy",
                     "settings", "transactions", "nested_helper"):
            (self.jobs / f"{name}.py").write_text("# fixture\n")
        self.engine = self.root / "DexGrasp/envs/dexonomy/physics/runtime.py"
        self.hydra = self.root / "config/envs/op/grasp.yaml"
        for path in (self.engine, self.hydra):
            path.parent.mkdir(parents=True)
            path.write_text("# fixture\n")
        self.config = {"source": str(self.root), "mode": "floating"}

    def test_each_runtime_dependency_changes_token(self):
        initial = token(self.config, self.driver)
        for path in (*self.jobs.glob("*.py"), self.engine, self.hydra):
            with self.subTest(path=path):
                original = path.read_text()
                path.write_text(original + "# changed\n")
                self.assertNotEqual(initial, token(self.config, self.driver))
                path.write_text(original)

    def test_removed_helper_changes_token_and_missing_mandatory_fails(self):
        initial = token(self.config, self.driver)
        (self.jobs / "nested_helper.py").unlink()
        self.assertNotEqual(initial, token(self.config, self.driver))
        (self.jobs / "inventory.py").unlink()
        with self.assertRaises(FileNotFoundError):
            token(self.config, self.driver)

    def test_installed_driver_must_match_configured_snapshot(self):
        installed = self.root / "worker.py"
        installed.write_bytes(self.driver.read_bytes())
        self.assertEqual(token(self.config, self.driver), token(self.config, installed))
        installed.write_text("# different installed worker\n")
        with self.assertRaisesRegex(ValueError, "executing worker"):
            token(self.config, installed)

    def test_config_boundaries(self):
        initial = token(self.config, self.driver)
        for field in ("stop_after_stage", "stop_after_jobs", "case_limit_s", "hard_deadline_epoch",
                      "stop_new_init_epoch"):
            self.assertEqual(initial, token({**self.config, field: 123}, self.driver))
        for field in ("mode", "checkpoint_schema", "refine_batch", "eval_batch"):
            self.assertNotEqual(initial, token({**self.config, field: "changed"}, self.driver))
