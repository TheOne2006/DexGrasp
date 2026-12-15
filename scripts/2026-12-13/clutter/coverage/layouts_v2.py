"""Inspect geometry, targets, interventions, IDs and designation before dynamic labels are generated."""

import gzip
import json
import multiprocessing as mp
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from common import STAGE, OUT, read, save, banned
from candidates import bank
from audit_layouts import inspect
from scenes import read_scene
from partitions import part, END, targets
from inventory import X, V, official_test


def one(i):
    a = inspect(i)
    if i < 36600:
        return a, list(range(a[1]))
    s = read_scene(i)
    indices = targets(s)
    assert bank()[s["assets"][s["targets"][0]]]["oid"] == s["focus"]
    return a, indices


def collect():
    t = time.monotonic()
    assets = bank()
    inv = {v["oid"]: v for v in read(STAGE / "assets/inventory.json")}
    assert len(assets) == 89060
    known = set()
    used = set()
    targeted = set()
    groups = ["train", "internal", "test"]
    summary = {
        g: {
            key: Counter()
            for key in ["totals", "recipe", "family", "release_mode", "structure", "size"]
        }
        for g in groups
    }
    bound = {g: set() for g in groups}
    seen = set()
    raw = set()
    maxp = 0.0
    maxd = 0.0
    blocked, hist = banned()
    cat = {}
    distances = defaultdict(list)
    with ProcessPoolExecutor(20, mp_context=mp.get_context("fork")) as pool:
        for a, selected in pool.map(one, range(END), chunksize=22):
            (
                i,
                n,
                layout,
                rec,
                ids,
                fam,
                release,
                off,
                num,
                key,
                overlap,
                drift,
                level,
                clearance,
                perturb,
                rejected,
                frames,
            ) = a
            assert key not in known, (i, key)
            known.add(key)
            split = part(i).split
            if rec == "planar":
                distances[min(int(level * 5), 4)].extend(clearance)
            g = summary[split]
            maxp = max(maxp, overlap)
            maxd = max(maxd, drift)
            g["totals"].update(
                dict(
                    scenes=1,
                    instances=n,
                    targets=len(selected),
                    context=n - len(selected),
                    with_elevated_object=int(off),
                    above_floor=num,
                    removal_gt_1cm=perturb,
                    rejected=rejected,
                    fall_frames=frames,
                )
            )
            for k, name in [
                ("recipe", rec),
                ("family", fam),
                ("release_mode", release),
                ("structure", layout),
                ("size", n),
            ]:
                g[k][name] += 1
            for j, k in enumerate(ids):
                used.add(k)
                r = assets[k]
                oid = r["oid"]
                o = inv[oid]
                seen.add(oid)
                raw.add(r["sha"])
                assert r["sha"] == o["sha"], (i, k, oid, "wrong mesh")
                role = "test" if o["role"] == "official" else o["role"]
                if str(k) not in cat:
                    cat[str(k)] = {
                        field: r[field] for field in ("key", "oid", "sha", "scale", "dataset", "origin")
                    }
                    cat[str(k)].update(split=role, official=o["official"], role=o["role"])
                if j not in selected:
                    continue
                assert role == split, (i, k, oid, role, split)
                if split == "train":
                    assert oid not in blocked and r["sha"] not in hist
                targeted.add(k)
                bound[split].add(oid)
            if (i + 1) % 4000 == 0:
                print(i + 1, len(used), len(seen), round(time.monotonic() - t, 2), flush=True)
    assert seen == set(inv) and len(raw) == 27841 and bound["test"] == official_test
    assert set.union(*bound.values()) == {k for k, v in inv.items() if v["role"] != "context"}
    for g in groups:
        actual = bound[g]
        summary[g]["totals"].update(
            distinct_target_ids=len(actual), distinct_target_meshes=len({inv[k]["sha"] for k in actual})
        )
        for b in groups:
            if g == b:
                continue
            assert actual.isdisjoint(bound[b])
            for feature in ["sha", "geom"]:
                assert {inv[k][feature] for k in actual}.isdisjoint({inv[k][feature] for k in bound[b]})
    result = dict(
        **summary,
        unique_layouts=len(known),
        unique_instances_by_id=len(seen),
        unique_meshes=len(raw),
        distinct_target_ids=sum(map(len, bound.values())),
        target_pairs=len(targeted),
        context_pairs=len(used - targeted),
        max_overlap_mm=maxp * 1000,
        max_control_drift_mm=maxd * 1000,
        split_id_overlap=0,
        split_sha_overlap=0,
        split_geom_overlap=0,
        protected_train_overlap=0,
        gap_p10_p50_p90_mm={
            k: __import__("numpy").percentile(v, [10, 50, 90]).round(3).tolist()
            for k, v in distances.items()
        },
    )
    print(json.dumps(result, ensure_ascii=False), flush=True)
    save(OUT / "receipts/scene-audit-v2.json", result)
    save(X / "primary.json", sorted(targeted))
    save(STAGE / "assets/catalog.json", dict(sorted(cat.items(), key=lambda p: int(p[0]))))
    # The standalone generator draws only from the training compartment.
    proposals = json.load(gzip.open(V / "assets/placements.json.gz"))
    assert all(cat[str(p["i"])]["split"] == "train" for p in proposals)
    choices = json.load(gzip.open(X / "goals.json.gz"))["options"]
    for oid, poses in choices.items():
        if inv[oid]["role"] == "train":
            proposals.extend(p for p in poses if p["i"] in targeted and p["i"] >= 42952)
    for p in read(OUT / "receipts/facets.json"):
        if "pose" in p and inv[p["uid"]]["role"] == "train":
            proposals.append(p["pose"])
    assert all(cat[str(p["i"])]["split"] == "train" for p in proposals)
    with gzip.open(STAGE / "assets/placements.json.gz", "wt", compresslevel=5) as f:
        json.dump(proposals, f, separators=(",", ":"))
    print("training placement options", len(proposals), len({p["i"] for p in proposals}), flush=True)


if __name__ == "__main__":
    collect()
