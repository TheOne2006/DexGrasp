"""Isolated integration check. Its files never become inputs to the training index."""

import os, sys, tempfile, json, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from collections import Counter
from common import read, save
import numpy as np
import engine as e, wave_replay as re
from engine import W, J


def check(k):
    out = demo / f"{k:06d}.npz"
    report = re.process(k, out)
    x = e.load(out)
    assert np.array_equal(x["strict"], (x["status"] == 0) & (x["axes"] == 500).all(1))
    report["rescued"] = int(((x["source"] > -1000000) & x["strict"]).sum())
    report["fm_verified"] = int(((x["source"] <= -1000000) & x["strict"]).sum())
    save(demo / f"{k:06d}.json", dict(report))
    return report


if __name__ == "__main__":
    e.init()
    demo = J / "reports" / "integration"
    demo.mkdir(exist_ok=True)
    n = 0
    while (W / "bank-0" / f"{n:05d}.npz").is_file() and n < 160:
        n += 1
    re.wave = 0
    re.fingerprint = read(J / "receipts/bank-0-a.json")["fingerprint"]
    re.limits = dict(per_target=32, attempts=64)
    with re.ThreadPoolExecutor(6) as pool:
        re.packed = list(pool.map(re.load, range(n)))
    tasks = sorted(int(p.stem) for p in (W / "reuse").glob("*.npz"))
    selected = sorted(np.random.default_rng(20261213).choice(tasks, 12, replace=False).tolist())
    save(demo / "manifest.json", dict(selected=selected, blocks=n, excluded=True))
    print(selected, n, flush=True)
    with ProcessPoolExecutor(12, mp_context=get_context("fork")) as pool:
        from concurrent.futures import as_completed

        fut = [pool.submit(check, k) for k in selected]
        total = Counter()
        for k in as_completed(fut):
            total.update(k.result())
            print(total, flush=True)
    save(J / "reports" / "integration.json", total)
