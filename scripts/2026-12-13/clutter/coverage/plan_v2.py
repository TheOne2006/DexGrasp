"""Assign foreground objects before the simulation. Test identities are never training targets."""

import os
import gzip
import json
from pathlib import Path
import h5py
from collections import defaultdict
import numpy as np
from common import WORK, OUT, read, save
from inventory import X, V, official_test

F = Path(os.environ["FWORK"])


def plan():
    roster = read(X / "all.json")
    byname = {q["oid"]: q for q in roster}
    profiles = json.load(gzip.open(X / "profiles/complete.json.gz"))
    core = read(WORK / "bank.json")
    source = read(F / "bank.json")
    assets = core + source
    keys = {(r["oid"], r["scale"]): len(core) + i for i, r in enumerate(source)}
    base_primary = read(V / "assets/catalog.json")
    options = defaultdict(list)
    for oid, p in profiles.items():
        for key in p["options"]:
            if (oid, key["scale"]) in keys:
                sid = keys[oid, key["scale"]]
            elif byname[oid]["role"] == "context":
                sid = len(assets)
                assets.append(
                    dict(
                        oid=oid,
                        dataset=byname[oid]["dataset"],
                        scale=key["scale"],
                        sha=p["sha"],
                        origin="context-only",
                        key="context-" + str(sid),
                        n=0,
                    )
                )
            else:
                continue
            assert assets[sid]["sha"] == p["sha"], (oid, sid)
            for pose in key["poses"]:
                options[oid].append(dict(**pose, i=sid))
    # Deduplicate roles by asset ID, not by scale. No test-derived object can be added as a foreground fallback.
    rng = np.random.default_rng(613)
    v1 = [(k, v) for k, v in base_primary.items() if v["split"] == "train"]
    solved = set()
    for p in sorted((V / "shards").glob("train-*.h5")):
        with h5py.File(p, "r") as g:
            solved.update(
                g["observations/object_id"].asstr()[:][np.unique(g["grasps/observation_index"][:])]
            )
    need = set(v["oid"] for _, v in v1) - solved
    assert len(solved) == 3905
    library = json.load(gzip.open(V / "assets/placements.json.gz"))
    for p in library:
        k = core[p["i"]]["oid"]
        if k in need:
            options[k].append(p)
    cases = defaultdict(list)
    for o in roster:
        if o["v1"] and o["oid"] not in need:
            continue
        if o["oid"] in options:
            cases[o["role"]].append(o["oid"])
    ids = []
    counts = {}
    for family, total in [("train", 21000), ("internal", 250), ("official", 2150)]:
        seq = sorted(cases[family])
        rng.shuffle(seq)
        assert len(seq) <= total and len(seq) > 0
        counts[family] = len(seq)
        ids += seq + list(rng.choice(seq, size=total - len(seq), replace=False))
    context = sorted(cases["context"])
    assert set(cases["official"]) == official_test
    for i, k in enumerate(ids):
        o = byname[k]
        label = "train" if i < 21000 else "internal" if i < 21250 else "official"
        assert o["role"] == label
        if label == "train":
            assert k not in official_test
    save(X / "allbank.json", assets)
    with gzip.open(X / "goals.json.gz", "wt", compresslevel=2) as f:
        json.dump(dict(ids=ids, options=options, context=context), f, separators=(",", ":"))
    summary = dict(
        unique_focus=counts,
        contexts=len(context),
        old_unresolved=len(need),
        total=len(ids),
        bank=len(assets),
        base=len(core),
        missing=[o["oid"] for o in roster if not o["v1"] and o["oid"] not in options],
    )
    print(summary)
    save(OUT / "receipts/coverage-plan.json", summary)


if __name__ == "__main__":
    plan()
