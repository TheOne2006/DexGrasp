"""Build paired Final conditions from the official Dexonomy Test inventories."""
from importlib.resources import files
import json
from pathlib import Path

import numpy as np

from DexGrasp.artifacts import new_output, sha256


def write_plan(official_root, output, *, seed, config=None, subset="full"):
    if subset not in ("full", "tiny"):
        raise ValueError(f"Unknown Final test subset: {subset}")
    settings = Path(config) if config else files("config").joinpath("test/final_conditions.json")
    ranges = np.asarray(json.loads(settings.read_text())["h32_ranges_mm"], dtype=float)
    if (ranges.shape != (3, 2) or not np.isfinite(ranges).all()
            or np.any(ranges[:, 0] < 0) or np.any(ranges[:, 0] >= ranges[:, 1])):
        raise ValueError("Expected three finite, increasing H32 intervals in millimetres")

    sources, objects = [], []
    for source in ("DGN_5k", "objaverse_5k"):
        inventory = json.loads((Path(official_root) / source / "valid_split/test.json").read_text())
        if not isinstance(inventory, list) or not inventory or len(set(inventory)) != len(inventory):
            raise ValueError(f"Invalid official test inventory for {source}")
        objects.extend(sorted(inventory))
        sources.extend([source] * len(inventory))

    rng = np.random.default_rng(seed)
    shape = (len(objects), 36)
    directions = rng.normal(size=(*shape, 3))
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    low, high = np.repeat(ranges, 12, axis=0).T
    depths = rng.uniform(low, high, size=shape)
    # Each condition owns a disjoint block of 100 noise seeds. Random-10 IDs
    # and CNF-ranked IDs both index this same block, with indices 0 through 99.
    pool_base = int(rng.integers(0, 2**60))
    pool_seed = pool_base + 100 * np.arange(np.prod(shape), dtype=np.int64).reshape(shape)
    random_ids = np.empty((*shape, 10), dtype=np.uint8)
    for row in random_ids.reshape(-1, 10):
        row[:] = rng.choice(100, size=10, replace=False)
    plan = dict(object_id=np.asarray(objects), source=np.asarray(sources),
                dirs=directions.astype(np.float32), h32=(depths / 1000).astype(np.float32),
                pool_seed=pool_seed, random_id=random_ids)
    if subset == "tiny":
        # Slice after all RNG draws so every condition reproduces its full-Test row.
        manifest = json.loads(files("config").joinpath("test/tiny_test.json").read_text())
        for source in ("DGN_5k", "objaverse_5k"):
            path = Path(official_root) / source / "valid_split/test.json"
            if sha256(path) != manifest["official_test_sha256"][source]:
                raise ValueError(f"Tiny Test official inventory changed for {source}")
        keys = {(row["source"], row["object_id"]) for row in manifest["objects"]}
        index = [i for i, key in enumerate(zip(sources, objects)) if key in keys]
        if len(keys) != 200 or len(index) != 200 or len(manifest["objects"]) != 200:
            raise ValueError("Tiny Test requires 200 unique official Test objects")
        plan = {key: values[index] for key, values in plan.items()}
        plan["full_object_index"] = np.asarray(index, dtype=np.int64)
    with new_output(Path(output)) as partial, partial.open("wb") as stream:
        np.savez_compressed(stream, seed=seed, object_id=plan["object_id"], source=plan["source"],
                            dirs=plan["dirs"], h32=plan["h32"], h32_ranges_mm=ranges,
                            pool_seed=plan["pool_seed"], random_id=plan["random_id"],
                            **({"full_object_index": plan["full_object_index"]} if subset == "tiny" else {}))
    count = len(plan["object_id"])
    return dict(output=str(output), objects=count, conditions=count * 36,
                proposals=count * 36 * 100, h32_ranges_mm=ranges.tolist())


def select_candidates(plan, scores, output):
    """Rank a full pool per condition. sample_index is its object-major flat index."""
    with np.load(plan) as data:
        random = data["random_id"]
    likelihood = np.load(scores, mmap_mode="r")
    if likelihood.shape != (*random.shape[:2], 100) or not np.isfinite(likelihood).all():
        raise ValueError("Expected 100 finite CNF log likelihoods per planned condition")
    top = np.argsort(-likelihood, axis=-1, kind="stable")[..., :10].astype(np.uint8)
    with new_output(Path(output)) as partial, partial.open("wb") as stream:
        np.savez_compressed(stream, random_id=random, top_id=top, plan_sha256=sha256(plan),
                            scores_sha256=sha256(scores))
    return dict(output=str(output), conditions=int(np.prod(top.shape[:2])))


def summarize_candidates(selection, reports):
    """Join replay verdicts to the original two selections; no replacement draws."""
    with np.load(selection) as data:
        random, top = (data[k].reshape(-1, 10) for k in ("random_id", "top_id"))
        plan_digest = str(data["plan_sha256"])
    outcomes = np.full((len(random), 100), -1, dtype=np.int8)
    selection_digest = sha256(selection)
    protocol = None
    control = None
    for report_path in reports:
        report = json.loads(Path(report_path).read_bytes())
        if report.get("schema") != "dexgrasp-physics-result/v1":
            raise ValueError("Expected a prediction physics result")
        if report.get("selection_sha256") != selection_digest:
            raise ValueError("Replay report does not match this Final selection")
        if report["protocol"] not in ("tabletop-noslip0/v2", "tabletop-noslip0/v4", "floating-noslip0/v1"):
            raise ValueError("Expected a current Final physics protocol")
        if protocol is not None and report["protocol"] != protocol:
            raise ValueError("Summarize one physics protocol at a time")
        protocol = report["protocol"]
        current = report.get("grasp_control", "open")  # pre-controller result archives
        if current not in ("open", "closed") or control is not None and current != control:
            raise ValueError("Summarize one grasp control mode at a time")
        control = current
        for row in report["results"]:
            i, j = row["sample_index"], row["candidate_index"]
            if not (0 <= i < len(random) and 0 <= j < 100) or outcomes[i, j] != -1:
                raise ValueError(f"Invalid or duplicate pool identity {(i, j)}")
            # Unknown results remain distinguishable from measured failures.
            verdict = row["physical_success"]
            status = row["status"]
            if status not in ("success", "failure", "invalid_input", "simulation_error"):
                raise ValueError(f"Unknown replay status {status}")
            expected = {"success": True, "failure": False}.get(status)
            if verdict is not expected:
                raise ValueError(f"Inconsistent replay verdict for {(i, j)}")
            outcomes[i, j] = -2 if verdict is None else int(verdict)

    def fraction(success, total, missing):
        return dict(success=success, total=total, missing=missing,
                    rate=None if missing else success / total)

    summary = dict(protocol=protocol, grasp_control=control, plan_sha256=plan_digest, selection_sha256=selection_digest)
    for name, ids in (("random10", random), ("top10", top), ("top1", top[:, :1])):
        values = np.take_along_axis(outcomes, ids, axis=1)
        wins = values == 1
        missing = values < 0
        summary[name + "_gsr"] = fraction(int(wins.sum()), values.size, int(missing.sum()))
        if ids.shape[1] == 10:
            any_win = wins.any(axis=1)
            unknown = ~any_win & missing.any(axis=1)
            summary[name + "_osr_at_10"] = fraction(int(any_win.sum()), len(ids), int(unknown.sum()))
    return summary
