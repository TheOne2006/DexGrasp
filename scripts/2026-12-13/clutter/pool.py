"""Gather the model inputs in on-disk order. One cache row per approved object-scale."""

from itertools import groupby
from pathlib import Path

import numpy as np
from common import CKPT, OUT, WORK, read, save, sha

if __name__ == "__main__":
    a = read(WORK / "bank.json")
    points = np.empty((len(a), 1024, 3), "f4")
    start = 0
    for origin, r in groupby(a, lambda x: x["origin"]):
        rows = list(r)
        with np.load(WORK / "bank" / Path(origin).with_suffix(".npz")) as f:
            cloud = f["cloud"]
            assert len(rows) == len(cloud)
            points[start : start + len(rows)] = cloud[[o["ci"] for o in rows]]
        start += len(rows)
    assert np.isfinite(points).all() and np.all(np.ptp(points, 1).max(1) > 0.001)
    tmp = WORK / "clouds.part.npy"
    np.save(tmp, points)
    tmp.rename(WORK / "clouds.npy")
    rec = dict(
        rows=len(points),
        sha=sha(WORK / "clouds.npy"),
        index_sha=sha(WORK / "bank.json"),
        weights=sha(CKPT),
    )
    print(rec)
    save(OUT / "receipts/clouds.json", rec)
