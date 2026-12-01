"""Source and configuration identity for the Dexonomy generation and replay engine."""
import hashlib
from pathlib import Path


def runtime_files(root, *, worker=None):
    """List the code and physics configuration to hash for a production worker."""
    root = Path(root)
    engine = root / "DexGrasp/simulation"
    config = root / "config/simulation"
    paths = [
        root / "DexGrasp/__init__.py",
        root / "config/__init__.py",
        *(engine / (name + ".py") for name in (
            "__init__", "acceptance_audit", "cli", "generation", "night_contracts",
            "preflight", "preparation_policy", "provenance", "three_pose_recipe",
        )),
    ]
    for pattern in ("tabletop*.py", "upstream*.py"):
        paths.extend(engine.glob(pattern))
    for package in ("data", "op", "production", "qp", "sim", "util"):
        paths.extend((engine / package).rglob("*.py"))
    for pattern in ("__init__.py", "*.json", "*.yaml", "hand/*.yaml", "op/*.yaml"):
        paths.extend(config.glob(pattern))
    if worker in {"prediction_worker.py", "diversity_worker.py"}:
        paths.extend(root / "DexGrasp" / name for name in (
            "artifacts.py", "Evaluation/__init__.py", "Evaluation/outcomes.py",
        ))
        paths.extend((root / "DexGrasp/geometry").glob("*.py"))
    if worker == "prediction_worker.py":
        paths.append(root / "DexGrasp/Evaluation/prediction_eval.py")
    if worker == "diversity_worker.py":
        diversity = root / "DexGrasp/Evaluation/diversity"
        paths.extend(diversity.glob("*.py"))
        paths.extend((diversity / "resources").glob("*"))
    return sorted(path.relative_to(root) for path in paths if path.is_file())


def runtime_hashes(root, *, worker=None):
    root = Path(root)
    return {
        path.as_posix(): hashlib.sha256((root / path).read_bytes()).hexdigest()
        for path in runtime_files(root, worker=worker)
    }
