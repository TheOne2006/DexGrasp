"""Overlap the first fully available production chunks with the end of generation.

Only start work if every scene, slot, input bank, and all supplemental predictions for a
10-layout chunk are complete. The normal farm reads the atomic result once, after the
full GPU guard and replay receipts pass. No abbreviated controls, no sample weighting.
"""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from multiprocessing import get_context
import time
import json
from collections import Counter
import numpy as np
import engine as e
import wave_replay as rw
from common import read, save, sha
from engine import W, V, J
from partitions import filename


def select():
    bank = {int(q.stem) for q in (W / "bank-0").glob("*.npz")}
    reused = {int(q.stem) for q in (W / "reuse").glob("*.npz")}
    required = {}
    for split, folder in [("train", "aid"), ("extra", "aid-extra")]:
        path = W / f"aid-{split}.json"
        assert sha(path) == read(J / "aux" / f"{split}-selection.json")["slots"]
        for i, (sid, j, oid) in enumerate(read(path)):
            assert (sid, j) not in required
            required[sid, j] = (folder, 128 * (i // 128), i % 128, oid)
    assert len(required) == 125135
    available = {
        (folder, int(q.stem.split("-")[1]))
        for folder in ("aid", "aid-extra")
        for q in (W / folder).glob("clutter-*.npz")
    }
    candidates = []
    for first in sorted({s // 50 * 50 for s in reused}):
        groups = {}
        for s in map(
            json.loads, (V / "scenes" / (filename(first) + ".jsonl")).read_text().splitlines()
        ):
            if s["id"] in e.keep:
                chunk = s["id"] // 10 * 10
                groups.setdefault(chunk, []).extend(
                    (s["id"], j, k) for j, k in enumerate(s["assets"])
                )
        for t, objects in groups.items():
            if t not in reused or (W / "wave0" / f"{t:06d}.npz").exists():
                continue
            need = {e.order[k] // 32 for _, _, k in objects}
            if need - bank:
                continue
            extra = [(sid, j, required[sid, j]) for sid, j, k in objects if (sid, j) in required]
            if not extra or any(r[:2] not in available for sid, j, r in extra):
                continue
            candidates.append((t, need, extra))
    np.random.default_rng(432013).shuffle(candidates)
    return candidates


def task(t):
    assert not (W / "wave0.json").exists()
    out = W / "wave0" / f"{t:06d}.npz"
    assert not out.exists()
    counts = rw.process(t, out)
    x = e.load(out)
    assert np.array_equal(x["strict"], (x["status"] == 0) & np.all(x["axes"] == 500, axis=1))
    accepted = x["strict"] & (x["source"] <= -2000000)
    solves = set(zip(x["scene"][accepted], x["slot"][accepted]))
    return dict(counts), len(solves)


if __name__ == "__main__":
    assert not (W / "wave0.json").exists()
    assert read(J / "aux/guard/runs/assist-hard/result.json")["status"] == "PASS"
    assert read(J / "aux/decision.json")["enable"]
    e.init()
    options = select()
    picks = options[:64]
    print("available full chunks", len(options), "assigned", len(picks), flush=True)
    if not picks:
        raise SystemExit(0)
    rw.wave = 0
    rw.fingerprint = read(J / "receipts/bank-0-a.json")["fingerprint"]
    rw.limits = dict(per_target=32, attempts=64)
    batches = sorted(set.union(*(b for t, b, extra in picks)))
    rw.packed = [None] * ((len(e.order) + 31) // 32)
    with ThreadPoolExecutor(6) as ex:
        for i, data in zip(batches, ex.map(rw.load, batches)):
            rw.packed[i] = data
    cache = {}
    weights = read(J / "aux/decision.json")["trained"]
    for t, b, extra in picks:
        for sid, j, (folder, start, index, oid) in extra:
            if (folder, start) not in cache:
                cache[folder, start] = e.load(W / folder / f"clutter-{start:05d}.npz")
            p = cache[folder, start]
            assert p["model"].item() == weights and int(p["step"]) == start
            a, z = p["offset"][index : index + 2]
            if z > a:
                rw.aid[sid, j] = (
                    oid,
                    p["ctrl"][a:z],
                    p["error"][a:z],
                    -2000000 - p["source"][a:z].astype("i4"),
                )
    (W / "wave0").mkdir(exist_ok=True)
    total = Counter()
    done = []
    start = time.time()
    print("prepared", len(batches), len(rw.aid), flush=True)
    with ProcessPoolExecutor(23, mp_context=get_context("fork")) as pool:
        tasks = {pool.submit(task, t): t for t, b, extra in picks}
        for future in as_completed(tasks):
            counts, helped = future.result()
            total.update(counts)
            total.update(aid_solved_slots=helped)
            done.append(tasks[future])
            print(
                len(done),
                len(picks),
                total["aid_positive"],
                total["positive"],
                round(time.time() - start, 2),
                flush=True,
            )
            save(
                J / "receipts/early.json",
                dict(
                    stage="wave0",
                    integrated_by="farm",
                    chunks=done,
                    counts=total,
                    originally_empty_slots=sum(len(extra) for t, b, extra in picks if t in done),
                    updated=time.time(),
                ),
            )
