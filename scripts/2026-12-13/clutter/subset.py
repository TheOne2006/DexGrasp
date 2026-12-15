"""Derive a row index without changing the original dataset. No source mesh, scene or grasp is overwritten."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import h5py
import numpy as np


def read(p):
    return json.loads(p.read_bytes())


def scan(entry):
    root, tag, exclude, quiet = entry
    mode = tag.split("-", 1)[0]
    assert mode == "train"
    with h5py.File(io.BytesIO((root / "shards" / (tag + ".h5")).read_bytes()), "r") as h:
        o = h["observations"]
        ids = o["object_id"].asstr()[:]
        sid = o["scene_id"].asstr()[:]
        excluded_scenes = set(sid[[v in exclude for v in ids]])
        ref = h["grasps/observation_index"][:]
        rejected = np.isin(sid[ref], sorted(excluded_scenes))
        if quiet:
            rejected |= ~h["grasps/quiet"][:].astype(bool)
        keep = np.flatnonzero(~rejected).tolist()
        assert not set(ids[ref[keep]]) & exclude
        assert not set(sid[ref[keep]]) & excluded_scenes
        session_ids = set(sid.tolist())
        assert len(session_ids) == 50
        return (
            tag,
            len(ref),
            keep,
            len(excluded_scenes),
            set(ids[ref[keep]]),
            set(ids[~np.isin(sid, sorted(excluded_scenes))]),
            len(set(sid[ref[keep]])),
        )


def subset(root, out, no_nc, cohort, workers, quiet=False):
    if out.exists():
        raise FileExistsError(out)
    inventory = read(root / "assets/inventory.json")
    nc = {v["oid"] for v in inventory if v.get("license") in ("by-nc", "by-nc-sa")} if no_nc else set()
    blocked = set(nc)
    while True:
        shapes = {r[k] for r in inventory if r["oid"] in blocked for k in ("sha", "geom")}
        new = {r["oid"] for r in inventory if r["sha"] in shapes or r["geom"] in shapes}
        if new == blocked:
            break
        blocked = new
    manifest = read(root / "manifest.json")
    tags = [
        f"train-{j // 50:04d}"
        for p in manifest["partitions"]
        if p["split"] == "train" and (cohort == "all" or p["source"] == cohort)
        for j in range(p["start"], p["end"], 50)
    ]
    out.parent.mkdir(exist_ok=True, parents=True)
    temp = out.with_name(out.name + ".tmp")
    if temp.exists():
        raise FileExistsError(temp)
    counts = Counter()
    ids = set()
    visible = set()
    refs = open(root / "splits/train.jsonl")

    def next_row():
        for ln in refs:
            record = json.loads(ln)
            stem = Path(record["shard"]).stem
            if stem in selected:
                yield record

    selected = set(tags)
    iterator = next_row()
    with ProcessPoolExecutor(workers) as ex, temp.open("x", buffering=2**20) as f:
        for tag, n, keep, omitted, objects, assets, positive_scenes in ex.map(
            scan, ((root, t, blocked, quiet) for t in tags), chunksize=4
        ):
            counts.update(
                examined=n,
                rows=len(keep),
                dropped_rows=n - len(keep),
                included_layouts=50 - omitted,
                positive_layouts=positive_scenes,
                dropped_layouts=omitted,
            )
            ids.update(objects)
            visible.update(assets)
            allowed = set(keep)
            for j in range(n):
                row = next(iterator)
                assert row == {"shard": f"shards/{tag}.h5", "grasp_index": j}, (
                    "foreign reference",
                    tag,
                    j,
                )
                if j in allowed:
                    f.write(json.dumps(row, separators=(",", ":")) + "\n")
    assert next(iterator, None) is None and not (visible & blocked)
    refs.close()
    protected = {r["oid"] for r in read(root / "reports/official-objects.json")["records"]}
    assert not ids & protected
    record = dict(
        filter_by_nc_metadata=no_nc,
        quiet_only=quiet,
        source_cohort=cohort,
        excluded_by_metadata=len(nc),
        excluded_after_geometry_match=len(blocked),
        distinct_target_ids_with_positives=len(ids),
        distinct_ids_in_included_layouts=len(visible),
        excluded_overlap=0,
        official_test_overlap=0,
        **counts,
        sha256=hashlib.sha256(temp.read_bytes()).hexdigest(),
    )
    if out.exists():
        raise FileExistsError(out)
    temp.replace(out)
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--no-nc",
        action="store_true",
        help="Omit every layout containing an NC-tagged object or a geometric alias.",
    )
    p.add_argument(
        "--quiet-only",
        action="store_true",
        help="Only strict positives within 20 mm and 15 degrees of bystander disturbance.",
    )
    p.add_argument("--cohort", choices=["all", "multi", "focus", "contrast"], default="all")
    p.add_argument("--workers", default=8, type=int)
    a = p.parse_args()
    if not __debug__:
        p.error("validation must be enabled")
    if a.out.suffix != ".jsonl":
        p.error("--out must end with .jsonl")
    audit = a.out.with_suffix(".json")
    if audit.exists():
        p.error("choose a new file name")
    record = subset(a.root, a.out, a.no_nc, a.cohort, a.workers, a.quiet_only)
    with audit.open("x") as f:
        json.dump(record, f, indent=2)
    print(record)
