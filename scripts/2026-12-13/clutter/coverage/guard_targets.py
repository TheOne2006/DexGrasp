"""Audit actual active target rows. Background-only occurrences are counted separately."""

from pathlib import Path
import time
import json
import io
from concurrent.futures import ProcessPoolExecutor
import h5py
import numpy as np
from inventory import official, official_train, official_test, OFFICIAL
from common import save, sha, OUT


def one(shard):
    is_training = shard.stem.startswith("train-")
    with h5py.File(io.BytesIO(shard.read_bytes()), "r") as h:
        o = h["observations"]
        ids = o["object_id"].asstr()[:]
        meshes = o["source_mesh_sha256"].asstr()[:]
        index = h["grasps/observation_index"][:]
        active = np.flatnonzero(np.bincount(index, minlength=len(ids)))
        count = len(index)
        truth = set(zip(ids[active], meshes[active]))
    targets = set()
    bg = set()
    tries = 0
    slot_total = 0
    with h5py.File(io.BytesIO((shard.parents[1] / "rollouts" / shard.name).read_bytes()), "r") as h:
        for s in h.values():
            target = s["target"][:]
            n = len(s["offered"])
            assert target.min() >= 0 and target.max() < n
            for j in range(n):
                ix = slot_total + j
                (targets if j in target else bg).add((ids[ix], meshes[ix]))
            slot_total += n
            tries += len(target)
    assert slot_total == len(ids) and truth <= targets
    return is_training, targets, bg, truth, count, tries


def rawhash(oid):
    for ds in official:
        if oid in official[ds]["test"]:
            return sha(OFFICIAL / ds / "processed_data" / oid / "mesh/simplified.obj")
    raise ValueError(oid)


def audit(root, name):
    folds = list(sorted((root / "shards").glob("*.h5")))
    groups = {
        a: dict(positive=set(), targets=set(), background=set(), trials=0, labels=0)
        for a in ["train", "test"]
    }
    t = time.time()
    with ProcessPoolExecutor(15) as e:
        h = set(e.map(rawhash, sorted(official_test), chunksize=8))
        print("test bank", len(official_test), len(h), flush=True)
        for j, (train, targets, bg, positive, count, trials) in enumerate(
            e.map(one, folds, chunksize=2)
        ):
            g = groups["train" if train else "test"]
            g["positive"] |= positive
            g["targets"] |= targets
            g["background"] |= bg
            g["trials"] += trials
            g["labels"] += count
            if j % 100 == 0:
                print(j, len(folds), round(time.time() - t, 1), flush=True)
    results = {}
    for k, g in groups.items():
        d = dict(labels=g["labels"], trials=g["trials"])
        for role in ["positive", "targets", "background"]:
            ids = {v[0] for v in g[role]}
            hashes = {v[1] for v in g[role]}
            d[role] = dict(
                unique_ids=len(ids),
                unique_hashes=len(hashes),
                test_id_overlap=len(ids & official_test),
                test_sha_overlap=len(hashes & h),
                official_train_overlap=len(ids & official_train),
            )
            if k == "train" and role != "background":
                assert not ids & official_test and not hashes & h
        results[k] = d
    obj_a = {v[0] for v in groups["train"]["targets"]}
    obj_b = {v[0] for v in groups["test"]["targets"]}
    assert not obj_a & obj_b
    results.update(
        official_ids=len(official_test), official_meshes=len(h), shards=len(folds), cross_target_ids=0
    )
    save(OUT / "receipts" / (name + ".json"), results)
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    import sys

    audit(Path(sys.argv[1]), sys.argv[2])
