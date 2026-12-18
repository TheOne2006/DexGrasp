"""Bind a checkpoint to its effective generation configuration and runtime snapshot."""

import hashlib
import json
from pathlib import Path

from DexGrasp.data.generation.provenance import runtime_hashes


def token(config, driver):
    root = Path(config["source"]).resolve()
    jobs = Path("DexGrasp/data/generation/jobs")
    sources = runtime_hashes(root)
    for helper in ("worker", "identity", "schedule", "inventory", "templates", "settings",
                   "transactions", "capacity_policy"):
        path = jobs / f"{helper}.py"
        if path.as_posix() not in sources:
            raise FileNotFoundError(root / path)

    # A directly invoked or installed worker must match the declared source snapshot too.
    driver = Path(driver).resolve()
    worker = jobs / "worker.py"
    if driver != (root / worker).resolve():
        if hashlib.sha256(driver.read_bytes()).hexdigest() != sources[worker.as_posix()]:
            raise ValueError("executing worker differs from the configured source")

    scheduling = {"stop_after_stage", "stop_after_jobs", "case_limit_s", "hard_deadline_epoch",
                  "stop_new_init_epoch"}
    from DexGrasp.envs.closed_loop import mode
    identity = {
        "grasp_control": mode(),
        "config": {key: value for key, value in config.items() if key not in scheduling},
        "runtime_source": sources,
    }
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
