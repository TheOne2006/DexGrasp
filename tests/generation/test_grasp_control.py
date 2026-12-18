"""Execution modes and shipped feedback code are part of job identity."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from DexGrasp.data.generation import provenance
from DexGrasp.data.generation.jobs import identity
from DexGrasp.envs.closed_loop import enabled, mode


class GraspControlTests(unittest.TestCase):
    def test_default_and_explicit_reference(self):
        with patch.dict(os.environ):
            os.environ.pop("DEXGRASP_GRASP_CONTROL", None)
            self.assertTrue(enabled())
            os.environ["DEXGRASP_GRASP_CONTROL"] = "open"
            self.assertFalse(enabled())
            os.environ["DEXGRASP_GRASP_CONTROL"] = "opne"
            with self.assertRaises(ValueError):
                mode()

    def test_code_and_mode_bound_to_worker(self):
        root = Path(provenance.__file__).resolve().parents[3]
        sources = provenance.runtime_files(root)
        for name in ("__init__.py", "cpu.py", "gpu.py", "ip.cpp", "feedback.cpp", "cone.h", "grasp.cu"):
            self.assertIn(Path("DexGrasp/envs/closed_loop") / name, sources)
        cfg = dict(source=str(root))
        worker = root / "DexGrasp/data/generation/jobs/worker.py"
        with patch.dict(os.environ, DEXGRASP_GRASP_CONTROL="open"):
            original = identity.token(cfg, worker)
        with patch.dict(os.environ, DEXGRASP_GRASP_CONTROL="closed"):
            self.assertNotEqual(original, identity.token(cfg, worker))
