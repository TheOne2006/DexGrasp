"""Enumerate locally available licensed project inputs and audit target identities separately from context."""

import os
import time
import csv
import hashlib
from pathlib import Path
import numpy as np
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from common import OUT, OFFICIAL, TT, ROOTS, read, save, sha

X = Path(os.environ["X"])
V = Path(os.environ["V1"])
web = Path(os.environ["WEB"])
objv = Path("../outputs/2026-12-11/objaverse_audit/objects.csv")
ref = read(V / "assets/catalog.json")
official = {
    name: {
        split: set(read(OFFICIAL / name / "valid_split" / (split + ".json")))
        for split in ["train", "test"]
    }
    for name in ROOTS
}
legacy = read(TT / "provenance/protected.json")
official_test = set.union(*(v["test"] for v in official.values()))
official_train = set.union(*(v["train"] for v in official.values()))


def get_lists():
    assert (
        len(official_test) == 2139
        and len(official_train) == 8551
        and not (official_train & official_test)
    )
    items = {}
    for name, sets in official.items():
        for kind, ids in sets.items():
            for oid in sorted(ids):
                assert oid not in items
                root = (OFFICIAL / name / "processed_data" if kind == "test" else ROOTS[name]) / oid
                items[oid] = dict(oid=oid, dataset=name, official=kind, root=str(root), category="")
    for row in csv.DictReader(objv.open()):
        uid = row["uid"]
        extras = row["split"] == "extra"
        if extras:
            assert uid not in items
            items[uid] = dict(
                oid=uid, dataset="objaverse_extra", official="extra", root=row["processed_root"]
            )
        else:
            assert items[uid]["official"] == row["split"]
        items[uid]["category"] = row["LVIS"]
        if row["processed_root"]:
            items[uid]["alt"] = row["processed_root"]
    return list(items.values())


def geometry_sig(raw):
    lines = b" ".join(line[2:] for line in raw.splitlines() if line.startswith(b"v "))
    v = np.fromstring(lines, sep=" ", dtype=np.float64).reshape(-1, 3)
    if not np.isfinite(v).all() or len(v) < 4 or np.ptp(v, axis=0).max() < 0.00001:
        raise ValueError("invalid v")
    # Vertex-set hash drops material, file order, scale and translation; no category-based exclusion.
    nv = np.unique(np.rint((v - v.min(0)) / np.ptp(v, axis=0).max() * 1.0e5).astype("<i4"), axis=0)
    return hashlib.sha256(nv.tobytes()).hexdigest()


def probe(o):
    oid = o["oid"]
    ds = o["dataset"]
    roots = [o["root"], o.get("alt", "")]
    if ds in ROOTS:
        roots.append(str(ROOTS[ds] / oid))
    for p in dict.fromkeys(roots):
        if not p:
            continue
        path = Path(p) / "mesh" / "simplified.obj"
        if not path.exists():
            continue
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        o.update(sha=digest, root=p)
        try:
            o["geom"] = geometry_sig(raw)
        except ValueError as e:
            o["reason"] = str(e)
        return o
    o["reason"] = "missing_simplified"
    return o


def check():
    raw = get_lists()
    start = time.monotonic()
    rows = []
    with ThreadPoolExecutor(26) as ex:
        for i, o in enumerate(ex.map(probe, raw), 1):
            rows.append(o)
            if i % 1000 == 0:
                print(i, len(raw), round(time.monotonic() - start, 1), flush=True)
    v1 = {v["oid"]: v for v in ref.values()}
    test = {k: {r[k] for r in rows if r["official"] == "test" and k in r} for k in ["sha", "geom"]}
    block = {
        k: {r[k] for r in rows if r.get("oid") in v1 and v1[r["oid"]]["split"] == "test" and k in r}
        for k in ["sha", "geom"]
    }
    legacy_ids = set(legacy["legacy_ids"])
    legacy_sha = set(legacy["mesh_sha256"])
    clashes = []
    for o in rows:
        oid = o["oid"]
        o["v1"] = v1[oid]["split"] if oid in v1 else None
        exclude = []
        if oid in official_test:
            exclude.append("test_id")
        for k in ("sha", "geom"):
            if o.get(k) in test[k]:
                exclude.append("test_" + k)
            if o.get(k) in block[k]:
                exclude.append("internal_" + k)
        if oid in legacy_ids or o.get("sha") in legacy_sha:
            exclude.append("protected")
        if o.get("reason"):
            exclude.append("no_geometry")
        o["exclude"] = exclude
        if o["v1"] == "train" and exclude:
            clashes.append((oid, exclude))
        if o["v1"] and o.get("sha") != v1[oid]["sha"]:
            raise ValueError(("v1 drift", oid))
    save(X / "roster.json", rows)
    report = dict(
        official_train=len(official_train),
        official_test=len(official_test),
        official_hashes=len(test["sha"]),
        eligible=len([o for o in rows if not o["exclude"]]),
        assets=sum("geom" in x for x in rows),
        count=len(rows),
        v1_conflicts=clashes,
        missing=[x["oid"] for x in rows if "geom" not in x],
        bans=Counter(k for r in rows for k in r["exclude"]),
        registry={
            n: {s: sha(OFFICIAL / n / "valid_split" / (s + ".json")) for s in ["train", "test"]}
            for n in ROOTS
        },
    )
    save(OUT / "receipts/coverage-inventory.json", report)
    print(
        {k: v for k, v in report.items() if k not in ("missing", "v1_conflicts", "registry")},
        "conflicts",
        len(clashes),
        clashes[:2],
    )


if __name__ == "__main__":
    check()
