"""Overlap the Eval CPU pass with later GPU chunks disjoint from the first Dev pass."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from multiprocessing import get_context
import time
from collections import Counter
import numpy as np
import engine as e
import wave_replay as rw
from common import read, save
from engine import W, J
from early import select, task


def safe_task(t):
    if (W / "wave0.json").exists():
        return None
    return task(t)


if __name__ == "__main__":
    assert not (W / "wave0.json").exists()
    assert read(J / "aux/guard/runs/assist-hard/result.json")["status"] == "PASS"
    assert read(J / "aux/decision.json")["enable"]
    assert (J / "receipts/reuse-eval.done").exists()
    e.init()
    # The first pool had already selected all inputs before writing its first result.
    # Only admit chunks containing files created AFTER that first atomic publication.
    first = min(
        (W / "wave0" / f"{t:06d}.npz").stat().st_mtime
        for t in read(J / "receipts/early.json")["chunks"]
    )
    fresh = {
        int(p.stem.split("-")[1])
        for p in (W / "aid-extra").glob("clutter-*.npz")
        if p.stat().st_mtime > first + 5
    }
    options = [
        (t, b, slots)
        for t, b, slots in select()
        if any(f == "aid-extra" and i in fresh for sid, j, (f, i, k, v) in slots)
    ]
    workers = 62
    picks = options[: workers * 2]
    receipt = "early-eval.json"
    print("fresh", len(fresh), len(options), "assigned", len(picks), flush=True)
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
    with ProcessPoolExecutor(workers, mp_context=get_context("fork")) as pool:
        tasks = {pool.submit(safe_task, t): t for t, b, extra in picks}
        for future in as_completed(tasks):
            outcome = future.result()
            if outcome is None:
                continue
            counts, helped = outcome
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
                J / "receipts" / receipt,
                dict(
                    stage="wave0",
                    integrated_by="farm",
                    chunks=done,
                    counts=total,
                    originally_empty_slots=sum(len(extra) for t, b, extra in picks if t in done),
                    updated=time.time(),
                ),
            )
