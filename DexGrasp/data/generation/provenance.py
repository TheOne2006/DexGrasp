"""Record the sources and physics configuration used by each generation or evaluation job."""
import hashlib
from pathlib import Path


def runtime_files(root, *, worker=None):
    """Return repository-relative paths that a worker can import from a source snapshot."""
    root = Path(root)
    paths = {
        root / name for name in (
            "DexGrasp/__init__.py", "DexGrasp/data/__init__.py",
            "DexGrasp/envs/__init__.py", "DexGrasp/envs/runtime.py", "DexGrasp/envs/sharpa_control.py", "config/__init__.py",
        )
    }
    for name in ("DexGrasp/data/generation", "DexGrasp/envs/dexonomy", "DexGrasp/envs/tabletop"):
        paths.update((root / name).rglob("*.py"))
    controller = root / "DexGrasp/envs/closed_loop"
    for suffix in (".py", ".cpp", ".cu", ".h"):
        paths.update(controller.glob("*" + suffix))
    if worker in {"floating_worker.py", "control_benchmark.py"}:
        paths.update((root / "DexGrasp").rglob("*.py"))
    config = root / "config/envs"
    for pattern in ("__init__.py", "*.json", "*.yaml", "hand/*.yaml", "op/*.yaml"):
        paths.update(config.glob(pattern))
    if worker in {"prediction_worker.py", "diversity_worker.py"}:
        paths.update(root / name for name in (
            "DexGrasp/artifacts.py", "DexGrasp/evaluation/__init__.py", "DexGrasp/evaluation/outcomes.py",
        ))
        paths.update((root / "DexGrasp/geometry").glob("*.py"))
    if worker == "prediction_worker.py":
        paths.update(root / "DexGrasp/evaluation" / name for name in ("prediction_eval.py", "replay_recipe.py", "replay_cache.py"))
    if worker == "diversity_worker.py":
        diversity = root / "DexGrasp/evaluation/diversity"
        paths.update(diversity.glob("*.py"))
        paths.update((diversity / "resources").glob("*.json"))
    return sorted(path.relative_to(root) for path in paths if path.is_file())


def runtime_hashes(root, *, worker=None):
    root = Path(root)
    return {
        path.as_posix(): hashlib.sha256((root / path).read_bytes()).hexdigest()
        for path in runtime_files(root, worker=worker)
    }
