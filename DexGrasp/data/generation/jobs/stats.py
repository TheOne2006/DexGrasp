"""Report saved progress without counting unfinished stages."""

import numpy as np


def progress(checkpoint):
    state = np.load(checkpoint / "state.npy", allow_pickle=True).item()
    rows = state["rows"]
    fields = ("init", "refined", "stable", "feedback", "init_wall_s", "refine_wall_s",
              "eval_wall_s", "prepare_s")
    return {
        "completed_jobs": len(rows),
        "planned_jobs": state.get("planned_jobs"),
        "totals": {field: sum(row[field] for row in rows) for field in fields},
        "checkpoint_root": str(checkpoint),
        "completion": "COMPLETE" if len(rows) == state.get("planned_jobs") else "PARTIAL",
    }
