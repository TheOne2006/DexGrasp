"""Pick comparison targets independently of outcomes, and separate unsolved training targets for production."""

import os, io, json, hashlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from common import save, read, sha
import numpy as np, h5py
from engine import W, V, J
from partitions import blocks, filename

O = J / "aux"


def sample(start):
    tag = filename(start)
    internal = tag.startswith("internal")
    items = []
    with h5py.File(io.BytesIO((V / "shards" / (tag + ".h5")).read_bytes()), "r") as h:
        g = h["observations"]
        pts = g["object_points"][:]
        env = g["scene_points"][:]
        mask = g["scene_mask"][:]
        ids = g["object_id"].asstr()[:]
        for r in map(json.loads, (V / "scenes" / (tag + ".jsonl")).read_text().splitlines()):
            sid = r["id"]
            if not internal and sid not in keep:
                continue
            rng = np.random.default_rng([613510, sid])
            js = r.get("targets", list(range(r["n"])))
            if not internal:
                js = [j for j in js if positives[offset[sid] + j] == 0]
            js = [j for j in js if (sid, j) not in primary]
            if not js:
                continue
            for j in js:
                i = r["observation_begin"] + j
                key = ids[i]
                assert inv[key]["role"] == "train" and key in eligible and sid in keep
                points = np.stack([pts[i], env[i][mask[i] == 0][:1024]])
                items.append((sid, j, key, points))
    return items


def main():
    global positives, offset, eligible, inv, keep
    with h5py.File(V / "reports/spatial.h5") as h:
        positives = h["positives"][:]
        offset = h["offset"][:]
    eligible = {row["oid"] for row in read(W / "bank.json")}
    keep = set(read(W / "train_ids.json"))
    inv = {row["oid"]: row for row in read(V / "assets/inventory.json")}
    global primary
    primary = {(sid, j) for sid, j, key in read(W / "aid-train.json")}
    sets = {}
    for split, cap in [("train", 125135 - len(primary))]:
        starts = [
            s
            for s in blocks(split)
            if split == "internal" or any(x in keep for x in range(s, s + 50))
        ]
        with ProcessPoolExecutor(12, mp_context=get_context("fork")) as pool:
            records = [r for p in pool.map(sample, starts) for r in p]
        assert len(records) == cap and len({(v[0], v[1]) for v in records} | primary) == 125135
        order = np.random.default_rng(513135).permutation(len(records))
        fresh = []
        rest = []
        seen = set()
        for i in order:
            r = records[int(i)]
            (rest if r[2] in seen else fresh).append(r)
            seen.add(r[2])
        chosen = sorted((fresh + rest)[:cap], key=lambda r: r[0])
        assert len(chosen) == cap
        sets[split] = set(v[2] for v in chosen)
        prefix = W / "aid-extra"
        np.save(prefix.with_suffix(".npy"), np.stack([r[3] for r in chosen]))
        save(prefix.with_suffix(".json"), [list(r[:3]) for r in chosen])
        assert len({(v[0], v[1]) for v in chosen}) == len(chosen)
        rec = dict(
            targets=cap,
            ids=len(sets[split]),
            clouds=sha(prefix.with_suffix(".npy")),
            slots=sha(prefix.with_suffix(".json")),
        )
        save(O / "extra-selection.json", rec)
        print(split, rec, flush=True)
    assert sets["train"] <= eligible


if __name__ == "__main__":
    main()
