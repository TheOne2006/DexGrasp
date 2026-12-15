"""Independently check target leakage from on-disk trials and training references.

Run: python code/check_split.py [--official-root path/to/dexonomy_official_test]
The default uses the sealed identity list. A supplied root re-checks the two raw registries and meshes.
"""

import argparse
import hashlib
import io
import json
import sys
import time
from pathlib import Path
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
import h5py


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def vertex_key(raw):
    xyz = np.fromstring(
        b" ".join(s[2:] for s in raw.splitlines() if s.startswith(b"v ")), sep=" ", dtype=np.float64
    ).reshape(-1, 3)
    if len(xyz) < 4 or not np.isfinite(xyz).all() or np.ptp(xyz, axis=0).max() < 1.0e-5:
        raise ValueError("invalid mesh")
    normalized = (xyz - xyz.min(0)) / np.ptp(xyz, axis=0).max()
    return digest(np.unique(np.rint(normalized * 100000).astype("<i4"), axis=0).tobytes())


def official_row(args):
    d, name, uid = args
    raw = (d / name / "processed_data" / uid / "mesh/simplified.obj").read_bytes()
    return dict(oid=uid, dataset=name, sha=digest(raw), geom=vertex_key(raw))


def official_registry(directory, workers):
    rows = []
    checksums = {}
    for ds in ("DGN_5k", "objaverse_5k"):
        raw = (directory / ds / "valid_split/test.json").read_bytes()
        ids = json.loads(raw)
        if len(ids) != len(set(ids)):
            raise ValueError("duplicated official test ID")
        checksums[ds] = digest(raw)
        rows.extend((directory, ds, uid) for uid in sorted(ids))
    with ProcessPoolExecutor(workers) as pool:
        records = list(pool.map(official_row, rows, chunksize=8))
    assert len(records) == len({x["oid"] for x in records}) == 2139
    return dict(official_test_sha256=checksums, records=records)


def read(path):
    return json.loads(path.read_bytes())


def validate(obj, protected):
    if not obj.isdisjoint(protected):
        raise ValueError("official test object in training targets")


def check_role(rec, split, as_target, protected):
    """A protected mesh may occlude a training object. It must never own a training proposal."""
    if not as_target:
        return
    if split == "train":
        for field in ("oid", "sha", "geom"):
            if rec[field] in protected[field]:
                raise ValueError(f"protected training target by {field}: {rec['oid']}")
    if rec["role"] != ("official" if split == "test" else split):
        raise ValueError(f"wrong role for {rec['oid']} in {split}")


def check_block(args):
    root, tag, split = args
    offset = 0
    active = set()
    positive = set()
    context = set()
    stats = Counter()
    with h5py.File(io.BytesIO((root / "shards" / (tag + ".h5")).read_bytes()), "r") as h:
        obs = h["observations"]
        gr = h["grasps"]
        uids = obs["object_id"].asstr()[:]
        sha = obs["source_mesh_sha256"].asstr()[:]
        scenes = obs["scene_id"].asstr()[:]
        slots = obs["instance"][:]
        refs = gr["observation_index"][:]
        trial = gr["attempt_index"][:]
        assert refs.min() >= 0 and refs.max() < len(uids)
        published = indices[tag]
        assert published == list(range(len(refs))), (tag, "split references")
        positive = set(zip(uids[refs], sha[refs]))
        stats["positive"] = len(refs)
    lines = (root / "scenes" / (tag + ".jsonl")).read_text().splitlines()
    assert len(lines) == 50
    with h5py.File(io.BytesIO((root / "rollouts" / (tag + ".h5")).read_bytes()), "r") as h:
        assert len(h) == 50
        seen = []
        for line in lines:
            s = json.loads(line)
            n = s["n"]
            sid = s["id"]
            key = f"{sid:06d}"
            assert s["split"] == split and s["observation_begin"] == offset
            assert sid // 50 == int(tag.rsplit("-", 1)[1])
            g = h[key]
            which = g["target"][:]
            screen = g["screen_target"][:]
            exposed = np.flatnonzero(g["offered"][:])
            strict = g["strict"][:]
            response = g["grasp_row"][:]
            assert np.array_equal(strict, (g["status"][:] == 0) & (g["axes"][:] == 500).all(axis=1))
            assert set(which) == set(exposed) == set(screen) == set(s.get("targets", range(n)))
            assert np.all(response[~strict] == -1)
            p = response[strict]
            seen.extend(p.tolist())
            assert np.array_equal(trial[p], np.flatnonzero(strict))
            assert np.array_equal(refs[p], offset + which[strict])
            assert which.min() >= 0 and which.max() < n
            if split == "test":
                assert len(exposed) == 1 and s["focus"] == uids[offset + exposed[0]]
            if "context_only" in s:
                assert set(s["context_only"]) == set(range(n)) - set(exposed)
            for j in range(n):
                i = offset + j
                assert slots[i] == j and scenes[i] == "C" + key
                rec = inventory[uids[i]]
                assert rec["sha"] == sha[i]
                (active if j in exposed else context).add((uids[i], sha[i]))
                check_role(rec, split, j in exposed, forbidden)
            stats.update(
                scenes=1,
                instances=n,
                targets=len(exposed),
                context=n - len(exposed),
                attempts=len(which),
                screen_rows=len(screen),
                solved=int(strict.any()),
            )
            offset += n
        assert sorted(seen) == list(range(len(refs))) and offset == len(uids)
    assert positive <= active
    return split, stats, active, positive, context


def verify(root, workers, original=None):
    global inventory, forbidden, indices
    manifest = read(root / "manifest.json")
    inventory = {v["oid"]: v for v in read(root / "assets/inventory.json")}
    reg = read(root / "reports/official-objects.json")
    if original and official_registry(original, workers) != reg:
        raise ValueError("official file or geometry changed")
    keys = ("oid", "sha", "geom")
    forbidden = {k: {v[k] for v in reg["records"]} for k in keys}
    assert len(forbidden["oid"]) == 2139 and len(forbidden["sha"]) == 2134
    for row in reg["records"]:
        assert all(inventory[row["oid"]][k] == row[k] for k in (*keys, "dataset"))
    indices = defaultdict(list)
    parts = {}
    jobs = []
    splits = ("train", "test", "internal")
    for split in splits:
        src = (
            root / "reports/internal-holdout.jsonl"
            if split == "internal"
            else root / "splits" / (split + ".jsonl")
        )
        with src.open() as f:
            for text in f:
                rec = json.loads(text)
                k = Path(rec["shard"]).stem
                assert k.startswith(split + "-") and rec["shard"] == f"shards/{k}.h5"
                indices[k].append(rec["grasp_index"])
        parts[split] = dict(totals=Counter(), proposed=set(), positive=set(), context=set())
    for p in manifest["partitions"]:
        for sid in range(p["start"], p["end"], 50):
            name = f"{p['split']}-{sid // 50:04d}"
            jobs.append((root, name, p["split"]))
    assert {p.stem for p in (root / "shards").glob("*.h5")} == {v[1] for v in jobs} == set(indices)
    start = time.monotonic()
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as ex:
        for j, (split, ct, active, positive, context) in enumerate(
            ex.map(check_block, jobs, chunksize=1), 1
        ):
            row = parts[split]
            row["totals"].update(ct)
            row["proposed"].update(active)
            row["positive"].update(positive)
            row["context"].update(context)
            if j % 100 == 0:
                print(j, len(jobs), round(time.monotonic() - start, 2), file=sys.stderr, flush=True)
    report = dict(
        schema="clutter-roles/v2",
        official_test_sha256=reg["official_test_sha256"],
        official_reference={k: len(v) for k, v in forbidden.items()},
        shards=len(jobs),
        splits={},
    )
    targets = {}
    for split, data in parts.items():
        q = {"totals": dict(data["totals"])}
        for k in ["scenes", "targets", "positive", "instances", "attempts"]:
            assert q["totals"][k] == manifest[split][k]
        for role in ("proposed", "positive", "context"):
            items = {u for u, _ in data[role]}
            values = {k: {inventory[x][k] for x in items} for k in keys}
            q[role] = dict(
                distinct={k: len(v) for k, v in values.items()},
                official_overlap={k: len(v & forbidden[k]) for k, v in values.items()},
            )
            if split == "train" and role != "context":
                for k in keys:
                    validate(values[k], forbidden[k])
            if split == "test" and role != "context":
                assert items <= forbidden["oid"]
            if role == "proposed":
                targets[split] = values
        report["splits"][split] = q
    assert targets["test"]["oid"] == forbidden["oid"]
    assert len(targets["train"]["oid"]) == 24588 and len(targets["internal"]["oid"]) == 1206
    for k in keys:
        for i, a in enumerate(splits):
            for b in splits[:i]:
                assert not targets[a][k] & targets[b][k], (a, b, k)
    report["cross_split_target_overlap"] = {k: 0 for k in keys}
    all_context = {x for z in parts.values() for x, d in z["context"]}
    all_targets = set.union(*(v["oid"] for v in targets.values()))
    assert all_context | all_targets == set(inventory)
    aliases = {k for k in all_context - all_targets if inventory[k]["role"] == "context"}
    assert len(aliases) == 42 and all_context - all_targets == aliases
    report["context_only_alias_ids"] = sorted(aliases)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--official-root", type=Path)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--write", type=Path)
    p.add_argument("--freeze-registry", action="store_true")
    a = p.parse_args()
    if not __debug__:
        p.error("audit requires checks enabled")
    if a.freeze_registry:
        if not a.official_root or not a.write:
            p.error("registry requires --official-root and --write")
        result = official_registry(a.official_root, a.workers)
    else:
        result = verify(a.root, a.workers, a.official_root)
        print(
            json.dumps({k: v for k, v in result.items() if k != "context_only_alias_ids"}), flush=True
        )
    if a.write:
        tmp = a.write.with_suffix(".next")
        tmp.write_text(json.dumps(result, separators=(",", ":")))
        tmp.replace(a.write)
