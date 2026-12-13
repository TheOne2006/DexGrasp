"""Pose-level publication and reproducible candidate/observation identities."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from DexGrasp.artifacts import sha256
from DexGrasp.data.generation.floating.sampling import samples

SCHEMA = "tabletop-t1-evaluator-pairs/v1"
FILES = ("scene.json", "observation.npz", "inputs.npz", "rows.jsonl")


def native(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=native,
                      ensure_ascii=False, allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def checked_field(value):
    if not isinstance(value, str) or value in ("", ".", "..") or "/" in value or "\x00" in value:
        raise ValueError("Invalid catalog path component")
    return value


def groups(task,budget=200):
    assert budget in (200,800)
    if task["split"] != "train" or task["dataset"] not in ("DGN_5k", "objaverse_5k"):
        raise ValueError("Expected a train catalog entry")
    checked_field(task["object_id"])
    code = task["scale_code"]
    if len(code) != 3 or not code.isdecimal() or not np.isclose(float(code)/100, task["scale"]):
        raise ValueError("Invalid scale binding")
    poses = sorted(task["poses"], key=lambda p: p["official_pose_index"])
    ids = [p["official_pose_index"] for p in poses]
    if not ids or len(set(ids)) != len(ids) or any(type(i) != int or i < 0 for i in ids):
        raise ValueError("Expected unique official stable poses")
    rows = list(samples(task, dict(seed=42, directions_per_scene=budget, samples_per_direction=1,
                                   directions="uniform_sphere")))
    return [(pose, rows[i::len(poses)]) for i, pose in enumerate(poses) if i < len(rows)]


def allocation(attempts):
    n = len(attempts)
    ids = [a["id"] for a in attempts]
    if not n or len(set(ids)) != n:
        raise ValueError("Invalid candidate allocation")
    arrays = dict(id=np.array(ids), direction=np.array([a["direction"] for a in attempts], np.float32),
                  noise_seed=np.array([a["noise_seed"] for a in attempts], np.uint64))
    for k, tail in (("keypoints", (3,21,3)), ("direct_controls", (3,29)),
                    ("projected_grasp", (29,)), ("refined_controls", (3,29))):
        arrays[k] = np.full((n, *tail), np.nan, np.float32)
    arrays["ik_diagnostics"] = np.full((n,3,4), np.nan, np.float64)
    rows = [dict(id=i, ik=None, projection=None, refine=None, lift=None, fixed=None, ramp=None) for i in ids]
    return arrays, rows


def validate_pairs(arrays, rows):
    if list(arrays["id"]) != [r["id"] for r in rows]:
        raise ValueError("Candidate rows do not align with direct inputs")
    for i, row in enumerate(rows):
        lift = row["lift"]
        if lift is None:
            if row["fixed"] is not None or row["ramp"] is not None:
                raise ValueError("Unmeasured lift with force labels")
            continue
        if (row["refine"] or {}).get("status") != "PASS" or not np.isfinite(arrays["refined_controls"][i]).all():
            raise ValueError("Lift without executable refined controls")
        if lift["status"] not in ("FAILED","INVALID","UNKNOWN","LIFTED"):
            raise ValueError("Unrecognized lift result")
        if lift["status"] != "LIFTED" and (row["fixed"] is not None or row["ramp"] is not None):
            raise ValueError("Unlifted candidate with post-lift measurements")
        ramp = row["ramp"] or {}
        if ramp.get("score") is not None:
            axes = ramp["directions"]
            if (set(axes) != {"+X","-X","+Y","-Y","+Z","-Z"} or
                    not all(v.get("load_mg") is not None and np.isfinite(v["load_mg"]) for v in axes.values())):
                raise ValueError("Incomplete six-axis continuous S")


@contextmanager
def pose_lock(folder):
    folder.parent.mkdir(exist_ok=True, parents=True)
    with (folder.parent / (folder.name + ".lock")).open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def verified(folder, identity, attempts):
    if not folder.exists():
        return False
    manifest = json.loads((folder / "COMMIT.json").read_text())
    if (manifest["schema"] != SCHEMA or manifest["identity"] != identity or
            manifest["count"] != len(attempts) or set(manifest["files"]) != set(FILES)):
        raise ValueError(f"Conflicting existing pose at {folder}")
    for name, digest in manifest["files"].items():
        if sha256(folder/name) != digest:
            raise ValueError(f"Corrupt published file {folder/name}")
    with np.load(folder/"inputs.npz", allow_pickle=False) as archive:
        if archive["id"].tolist() != [a["id"] for a in attempts]:
            raise ValueError("Published candidate assignment mismatch")
    return True


def publish(folder, identity, scene, cloud, arrays, rows):
    validate_pairs(arrays, rows)
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix="."+folder.name+"-") as temp:
        path = Path(temp)
        (path/"scene.json").write_text(encode(scene)+"\n")
        np.savez_compressed(path/"observation.npz", **cloud)
        np.savez_compressed(path/"inputs.npz", **arrays)
        (path/"rows.jsonl").write_text("".join(encode(row)+"\n" for row in rows))
        files = {name: sha256(path/name) for name in FILES}
        (path/"COMMIT.json").write_text(encode(dict(schema=SCHEMA, files=files, identity=identity,
                                                    count=len(rows)))+"\n")
        for file in path.iterdir():
            with file.open("rb") as handle:
                os.fsync(handle.fileno())
        path.rename(folder)
        parent_fd = os.open(folder.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(parent_fd)
        finally:
            os.close(parent_fd)


def save_refined(path, identity, arrays, rows, physics, names):
    """Commit the original outputs and controls before starting lift or any axes."""
    meta = dict(identity=identity, rows=rows, refine_physics=physics, joint_order=names)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name+".", delete=False) as handle:
        name = Path(handle.name)
        try:
            np.savez_compressed(handle, metadata=np.array(encode(meta)), **arrays)
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(name, path)
        finally:
            name.unlink(missing_ok=True)


def load_refined(path, identity, attempts):
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(archive["metadata"].item())
        arrays = {k:archive[k] for k in archive.files if k != "metadata"}
    if meta["identity"] != identity or arrays["id"].tolist() != [a["id"] for a in attempts]:
        raise ValueError("Foreign refinement checkpoint")
    validate_pairs(arrays, meta["rows"])
    return arrays, meta["rows"], meta["refine_physics"], meta["joint_order"]
