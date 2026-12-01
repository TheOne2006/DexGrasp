"""Verify the stage ledger and family archive saved by a grouped generation attempt."""

from collections import Counter
import hashlib
import json
from pathlib import Path
from pickle import UnpicklingError

import numpy as np

from DexGrasp.data.generation.jobs.inventory import SCHEMAS
from DexGrasp.data.generation.jobs.verify_stages import stage_report


def verify_archive(checkpoint, state, family_capacity):
    if state["schema"] not in (*SCHEMAS.values(), "tabletop-single-gpu/v1"):
        raise ValueError(f"unsupported checkpoint schema {state['schema']!r}")
    ids = []
    families = {}
    bundles = {}
    for family, refs in state["family_archive"].items():
        for ref in refs:
            path = checkpoint / ref["path"]
            if path not in bundles:
                if hashlib.sha256(path.read_bytes()).hexdigest() != state["artifacts"][ref["path"]]:
                    raise ValueError(f"feedback bundle checksum changed: {ref['path']}")
                bundles[path] = np.load(path, allow_pickle=True).item()
            item = bundles[path]["prepared"][ref["index"]]
            if item["hand_path"] != ref["id"] or item["tmpl_name"] != family:
                raise ValueError(f"feedback reference disagrees with bundle: {ref['id']}")
            if not float(np.asarray(item["n_evo"]).reshape(-1)[0]) <= 2:
                raise ValueError(f"feedback exceeds the evolution limit: {ref['id']}")
            ids.append(ref["id"])
        families[family] = len(refs)

    buffer = state["template_buffer"]
    names = buffer["tmpl_name"]
    seed_count = len(set(names))
    if len(set(names[:seed_count])) != seed_count:
        raise ValueError("seed templates must have distinct families")
    if not all(Path(path).is_file() for path in buffer["hand_path"][:seed_count]):
        raise ValueError("missing seed template")
    if not all(float(np.asarray(n).reshape(-1)[0]) == 0 for n in buffer["n_evo"][:seed_count]):
        raise ValueError("seed templates must have evolution count zero")
    if not set(buffer["hand_path"][seed_count:]).issubset(ids):
        raise ValueError("active feedback templates missing from the archive")
    distribution = Counter(names)
    if any(n > family_capacity + 1 for n in distribution.values()):
        raise ValueError("active template count exceeds family capacity")
    if len(ids) != len(set(ids)) or set(ids) != set(state["feedback_seen_ids"]):
        raise ValueError("archived and committed feedback identities disagree")
    return {
        "schema": state["schema"],
        "persistent_family_history": families,
        "persisted_feedback_ids": len(ids),
        "active_distribution": dict(distribution),
    }


def verify(checkpoint, output, family_capacity):
    errors = (ValueError, KeyError, IndexError, OSError, EOFError, TypeError, UnpicklingError)
    try:
        state = np.load(checkpoint / "state.npy", allow_pickle=True).item()
        report = stage_report(checkpoint, state)
    except errors as exc:
        report = {"status": "FAIL", "bad": [["stage_ledger", str(exc)]]}
    output.with_suffix(".stages.json").write_text(json.dumps(report, indent=2))
    if report["status"] == "PASS":
        try:
            report.update(verify_archive(checkpoint, state, family_capacity))
        except errors as exc:
            report.update(status="FAIL", bad=[["family_archive", str(exc)]])
    output.write_text(json.dumps(report, indent=2))
    return report
