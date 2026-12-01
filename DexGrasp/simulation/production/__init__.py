"""Grouped grasp generation, resource admission, and checkpoint recovery."""
import os
from pathlib import Path


def module_environment(source=None):
    """Make the selected package available to a child interpreter in the caller's directory."""
    root = Path(source).resolve() if source is not None else Path(__file__).resolve().parents[3]
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(root) + (os.pathsep + existing if existing else "")
    return env
