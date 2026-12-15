"""Expose both members of a spatial contrast to exactly the same object-frame hand controls."""

import io
import sys
from collections import Counter
import numpy as np
from common import WORK, HAND, read
from candidates import attempt, bank, order, screen
from playback import Replay
from batch import path, by_id, dispatch, store_scene, summarize
from scenes import read_scene
from partitions import targets
import recover


def matched_order(both, data, limit):
    # Symmetric ranking on the union of both coarse screens. No use of dynamic outcomes.
    score, source = data[-2:]
    if not len(source):
        return []
    contenders = [order(test, score, source) for test in both]
    ranks = []
    for test, picks in zip(both, contenders):
        st = test[3]
        depth = np.nan_to_num(st[:, :3], nan=1.0) @ np.array([380.0, 180.0, 280.0])
        loss = depth + np.nan_to_num(9 - st[:, 3], nan=9.0) * 0.28 - 2.0 * test[4]
        perm = np.argsort(loss, kind="stable")
        rank = np.empty(len(perm), float)
        rank[perm] = np.arange(len(perm)) + 16
        rank[list(picks)] = np.arange(len(picks))
        ranks.append(rank)
    rank = np.minimum(*ranks) + 0.24 * np.maximum(*ranks)
    return np.argsort(rank, kind="stable")[:limit].tolist()


def one(sid):
    pair = [read_scene(sid), read_scene(sid + 1)]
    j = pair[0]["targets"][0]
    item = pair[0]["assets"][j]
    assert pair[0]["assets"] == pair[1]["assets"] and pair[1]["targets"] == [j]
    assert pair[0]["bin"] == pair[1]["bin"] and pair[0]["twin"] == sid + 1 and pair[1]["twin"] == sid
    secondary = selection is not None
    out = [path(k, "extra-rollouts" if secondary else "attempts") for k in (sid, sid + 1)]
    if all(p.exists() for p in out):
        total = Counter()
        for p in out:
            with np.load(io.BytesIO(p.read_bytes())) as z:
                total.update(summarize(z))
        return total
    items = [bank()[k] for k in pair[0]["assets"]]
    assert items[j]["oid"] == pair[0]["focus"] and all(len(targets(s)) == len(items) for s in pair)
    if secondary:
        k = selection[sid]
        record = jobs[k]
        assert (
            record["scene"] == sid
            and record["twin"] == sid + 1
            and record["asset"] == item
            and record["target"] == j
        )
        empty = (np.array([]), np.array([]), np.array([]), np.array([], dtype="i4"))
        pools = [empty for _ in items]
        pools[j] = recover.extra(k)
    else:
        pools = [by_id(k) for k in pair[0]["assets"]]
        assert all(len(p[0]) for p in pools)
    sims = [Replay(s, items, WORK / "meshes", HAND / "right_kp.xml", WORK / "replay.so") for s in pair]
    focus = pools[j]
    if len(focus[0]):
        tests = [screen(sim, j, focus) for sim in sims]
        common = matched_order(tests, focus, 12)
    else:
        tests = [None, None]
        common = []
    total = Counter()
    targets_order = []
    for k, (s, sim, prepared, dest) in enumerate(zip(pair, sims, tests, out, strict=True)):
        results = []
        for idx, pool in enumerate(pools):
            if idx == j:
                results.append(
                    attempt(sim, j, pool, cap=12, early=False, prepared=prepared, selections=common)
                )
            else:
                results.append(attempt(sim, idx, pool, cap=8, early=True))
        dest.parent.mkdir(parents=True, exist_ok=True)
        z = store_scene(sid + k, s, sim, pools, results, dest)
        assert not np.any(z["status"] == 1), (sid + k, "fault")
        if not secondary:
            assert set(z["target"]) == set(targets(s))
        else:
            assert set(z["target"]) <= {j}
        targets_order.append(z["source"][z["target"] == j])
        total.update(summarize(z))
    assert np.array_equal(*targets_order)
    total["pairs"] = 1
    total["matched_controls"] = len(common)
    return total


if __name__ == "__main__":
    name = sys.argv[1]
    start, end, workers = map(int, sys.argv[2:5])
    assert start % 2 == end % 2 == 0 and start >= 60000
    if len(sys.argv) > 5:
        recover.base = WORK / "extra" / sys.argv[5]
        jobs = read(recover.base / "jobs.json")
        selection = {r["scene"]: i for i, r in enumerate(jobs)}
        ids = sorted(selection)
    else:
        selection = None
        ids = list(range(start, end, 2))
    dispatch(start, end, workers, name, one, ids, need_primary=selection is None)
