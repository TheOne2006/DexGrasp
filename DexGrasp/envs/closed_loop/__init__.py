"""Execution policy shared by Sharpa production and physical evaluation."""
import os


def mode() -> str:
    """Select once per job, before creating workers, workspaces or CUDA graphs."""
    value = os.environ.get("DEXGRASP_GRASP_CONTROL", "closed").strip().lower()
    if value not in ("closed", "open"):
        raise ValueError("DEXGRASP_GRASP_CONTROL must be 'closed' or 'open'")
    return value


def enabled() -> bool:
    return mode() == "closed"
