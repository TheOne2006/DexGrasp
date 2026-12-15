"""Restartable scene manufacturing. No frame, view or rejected layout is counted twice."""

import argparse
import concurrent.futures as cf
import json
import multiprocessing as mp
import time
from collections import Counter

import numpy as np
from common import OUT, WORK, arrays, save
from placement import PLAN, Reject, load, propose
from settle import settle


def scene_file(i):
    return WORK / "settled" / f"{i // 1000:03d}" / f"{i:06d}.npz"


def read_scene(i, track=False):
    with np.load(scene_file(i), allow_pickle=False) as z:
        s = json.loads(z["meta"].item())
        if s["id"] != i:
            raise ValueError("layout identity mismatch")
        return (s, z["fall"]) if track else s


def one(i):
    mode = PLAN[i % len(PLAN)]
    err = Counter()
    out = scene_file(i)
    if not out.parent.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
    if out.is_file():
        return read_scene(i)
    for attempt in range(160):
        try:
            scene, tr = settle(propose(i, attempt, mode))
            scene["rejected"] = dict(err)
            arrays(out, meta=json.dumps(scene, separators=(",", ":"), allow_nan=False), fall=tr)
            return scene
        except Reject as e:
            err[str(e)] += 1
    return dict(id=i, requested=mode, rejected=dict(err), error="retry limit")


def generate(start, end, workers, name):
    load()
    for k in range(start // 1000, 1 + (end - 1) // 1000):
        (WORK / "settled" / f"{k:03d}").mkdir(parents=True, exist_ok=True)
    counts = Counter()
    hist = Counter()
    fail = []
    causes = Counter()
    instances = 0
    off = 0
    t0 = time.monotonic()
    receipt = OUT / "receipts" / (name + ".json")
    with cf.ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as ex:
        jobs = {ex.submit(one, i): i for i in range(start, end)}
        for pos, f in enumerate(cf.as_completed(jobs), 1):
            try:
                s = f.result()
            except Exception as exc:
                print(jobs[f], repr(exc), flush=True)
                raise
            causes.update(s["rejected"])
            if "error" in s:
                fail.append(s)
                print("failed", s, flush=True)
            else:
                counts[s["requested"]] += 1
                hist[s["n"]] += 1
                instances += s["n"]
                off += bool(s["physics"]["off"])
            if pos % 100 == 0 or pos == end - start:
                elapsed = round(time.monotonic() - t0, 2)
                print(
                    pos,
                    "of",
                    end - start,
                    "ok",
                    sum(counts.values()),
                    "targets",
                    instances,
                    "off",
                    off,
                    "s",
                    elapsed,
                    "rate",
                    round(pos / max(elapsed, 0.01), 2),
                    "rejections",
                    causes.most_common(3),
                    flush=True,
                )
                save(
                    receipt,
                    dict(
                        start=start,
                        end=end,
                        checked=pos,
                        counts=counts,
                        hist=hist,
                        instances=instances,
                        above_floor=off,
                        seconds=elapsed,
                        rejected=causes,
                        failures=fail,
                    ),
                )
    if fail:
        raise RuntimeError(str(len(fail)) + " layouts not complete")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("start", type=int)
    p.add_argument("end", type=int)
    p.add_argument("workers", type=int)
    p.add_argument("name")
    a = p.parse_args()
    generate(a.start, a.end, a.workers, a.name)
