"""Symmetric follow-up: if either twin has no first-pass focus success, give both the same new poses."""

import sys
import io
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from batch import path
from common import WORK, OUT, save
from scenes import read_scene
from world import rotation


def job(i):
    s = read_scene(i)
    j = s["targets"][0]
    assert s["twin"] == i + 1

    def ok(sid):
        with np.load(io.BytesIO(path(sid).read_bytes())) as z:
            assert (z["target"] == j).any() and not (z["status"] == 1).any()
            return bool(
                np.any((z["target"] == j) & (z["status"] == 0) & np.all(z["axes"] == 500, axis=1))
            )

    if ok(i) and ok(i + 1):
        return None
    q = np.array(s["settled"][j])
    yaw = np.arctan2(q[1], q[0])
    rays = [[0.0, 0.0, -1.0]]
    for k, e in enumerate([10, 15, 24, 30, 46, 55, 18, 33, 40, 60, 74]):
        phi = yaw + k * 2.39996323
        angle = np.deg2rad(e)
        rays.append([np.cos(phi) * np.sin(angle), np.sin(phi) * np.sin(angle), -np.cos(angle)])
    return dict(
        scene=i,
        twin=i + 1,
        target=j,
        asset=s["assets"][j],
        directions=(np.array(rays) @ rotation(q[3:]).as_matrix()).round(8).tolist(),
    )


def main():
    name = sys.argv[1]
    start, end = map(int, sys.argv[2:4])
    with ProcessPoolExecutor(14) as pool:
        rows = [x for x in pool.map(job, range(start, end, 2), chunksize=4) if x]
    out = WORK / "extra" / name
    out.mkdir(parents=True, exist_ok=True)
    print("Generating equal proposals for", len(rows), "of", (end - start) // 2, "pairs")
    save(out / "jobs.json", rows)
    save(
        OUT / "receipts" / (name + "-mine.json"),
        dict(start=start, end=end, unresolved=len(rows), jobs=len(rows), symmetric=True),
    )


if __name__ == "__main__":
    main()
