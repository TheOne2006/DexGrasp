import unittest
from DexGrasp.envs.runtime import check_device_build
from DexGrasp.data.generation.__main__ import validate_execution_window


class Portability(unittest.TestCase):
    def test_blackwell_rejects_old_torch_and_wrong_wheel(self):
        for version,cuda,arch in [('2.5.1','12.1',['sm_120']),('2.7.0','12.8',['sm_89'])]:
            with self.assertRaises(ValueError):check_device_build((12,0),version,cuda,arch,'570.86.10')
        check_device_build((12,0),'2.7.0','12.8',['sm_120'],'570.86.10')

    def test_ada_does_not_require_blackwell_wheel(self):
        check_device_build((8,9),'2.5.1+cu121','12.1',['sm_89'],'570.86.10')

    def test_product_can_exceed_task_budget(self):
        validate_execution_window(dict(hard_deadline_epoch=10000,case_limit_s=7200),now=100)

    def test_continuous_is_explicit_and_cannot_inherit_budget(self):
        validate_execution_window(dict(continuous=True),now=100)
        with self.assertRaises(ValueError):validate_execution_window(dict(continuous=True,case_limit_s=600),now=100)
        with self.assertRaises(ValueError):validate_execution_window({},now=100)

    def test_public_imports_are_lightweight(self):
        import subprocess, sys
        code = 'import sys; import DexGrasp.evaluation.prediction_eval, DexGrasp.data.generation.__main__, DexGrasp.envs.runtime; assert "warp" not in sys.modules and "torch" not in sys.modules'
        subprocess.run([sys.executable, '-c', code], check=True)

    def test_archived_worker_sources_are_independently_importable(self):
        from pathlib import Path
        import os
        import shutil
        import subprocess
        import sys
        import tempfile
        from DexGrasp.data.generation import provenance

        source = Path(provenance.__file__).resolve().parents[3]
        workers = {
            "worker.py": "DexGrasp.data.generation.jobs.worker",
            "prediction_worker.py": "DexGrasp.evaluation.prediction_eval",
            "diversity_worker.py": "DexGrasp.evaluation.diversity",
        }
        for worker, module in workers.items():
            with self.subTest(worker=worker), tempfile.TemporaryDirectory() as tmp:
                archive = Path(tmp)
                for path in provenance.runtime_files(source, worker=worker):
                    target = archive / path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source / path, target)
                code = (
                    "import importlib, pathlib, sys; "
                    "path = pathlib.Path(importlib.import_module(sys.argv[1]).__file__).resolve(); "
                    "assert path.is_relative_to(pathlib.Path.cwd())"
                )
                subprocess.run([sys.executable, "-c", code, module], cwd=archive, check=True,
                               env={**os.environ, "PYTHONPATH": str(archive)})



class ImageProfiles(unittest.TestCase):
    def test_rejects_mixed_physics_versions(self):
        from DexGrasp.envs.runtime import physics_profile, PHYSICS
        self.assertEqual(physics_profile(PHYSICS), 'dexgrasp-4.1')
        with self.assertRaises(ValueError):
            physics_profile({**PHYSICS, 'mujoco-warp': '3.17.0'})

    def test_image_gpu_profile_accepts_cuda12_build(self):
        from unittest.mock import patch
        from DexGrasp.envs.runtime import require_mixed_warp, PHYSICS
        versions = {**PHYSICS, 'warp-lang': '1.20.0+cu12'}
        with patch('importlib.metadata.version', side_effect=versions.__getitem__):
            self.assertEqual(require_mixed_warp(), 'dexgrasp-4.1')

    def test_cpu_preflight_rejects_missing_generation_dependency(self):
        from importlib.metadata import PackageNotFoundError
        from unittest.mock import patch
        from DexGrasp.envs.runtime import inspect_runtime, PHYSICS
        def version(name):
            if name == 'cuda-bindings':
                raise PackageNotFoundError(name)
            return PHYSICS.get(name, 'fixture')
        with patch('importlib.metadata.version', side_effect=version):
            with self.assertRaises(PackageNotFoundError):
                inspect_runtime()

    def test_snapshot_records_actual_engine(self):
        import mujoco
        from DexGrasp.envs.tabletop.protocol import CpuBatch
        self.assertEqual(CpuBatch.backend, 'mujoco-' + mujoco.__version__)
