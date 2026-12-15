"""Mine untouched layouts from the original replay. Rank by actual top surface and support load."""

import io
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from batch import path
from common import OUT, WORK, read, save
from scenes import read_scene
from world import rotation

clouds = None


def mine(i):
    p = path(i)
    if not p.exists():
        return None
    with np.load(io.BytesIO(p.read_bytes()), allow_pickle=False) as z:
        strong = (z["status"] == 0) & (z["axes"] == 500).all(1)
        if i >= 36600:
            focus = read_scene(i)["targets"][0]
            strong &= z["target"] == focus
        if strong.any():
            return []
        passed = np.bincount(z["target"][z["status"] == 0], minlength=int(z["n"]))
    s = read_scene(i)
    if not os.environ.get("INCLUDE_TEST") and 36000 <= i < 36600:
        raise RuntimeError("holdout is separate")
    q = np.array(s["settled"])
    R = rotation(q[:, 3:]).as_matrix()
    p = clouds[s["assets"]] @ R.transpose(0, 2, 1) + q[:, None, :3]
    hi = p[:, :, 2].max(1)
    center = p.mean(1)
    # Orthographic order at 5 mm to distinguish an exposed top from an occluded support.
    cell = np.floor(p[:, :, :2].reshape(-1, 2) / 0.005).astype("i4")
    _, ix = np.unique(cell[:, 0] * 10000 + cell[:, 1], return_inverse=True)
    z = p[:, :, 2].ravel()
    top = np.zeros(ix.max() + 1) - 1
    np.maximum.at(top, ix, z)
    seen = np.mean((z >= top[ix] - 0.003).reshape(s["n"], -1), axis=1)
    free = np.ones(s["n"])
    for a, b, f in s["physics"]["edges"]:
        if 1 <= a <= s["n"]:
            free[a - 1] = 0
    priority = hi + 0.085 * seen + 0.05 * free + 0.025 * (passed > 0)
    jobs = []
    for j in np.argsort(-priority):
        if "targets" in s and j not in s["targets"]:
            continue
        # Wrist approaches from the central opening; vary yaw on the oblique cone.
        xy = center[j, :2]
        a = np.arctan2(xy[1], xy[0])
        rays = [[0.0, 0.0, -1.0]]
        for idx, elev in enumerate([14, 24, 32, 42, 18, 34, 47, 26, 36, 50, 30]):
            phi = a + (0 if idx == 0 else idx * 2.3999632297)
            st = np.sin(np.deg2rad(elev))
            rays.append([np.cos(phi) * st, np.sin(phi) * st, -np.cos(np.deg2rad(elev))])
        jobs.append(
            dict(
                scene=i,
                target=int(j),
                asset=s["assets"][j],
                directions=(np.array(rays) @ R[j]).round(8).tolist(),
                exposed=round(float(seen[j]), 4),
                top_m=round(float(hi[j]), 5),
            )
        )
    return jobs


def main():
    global clouds
    name = sys.argv[1]
    start, end = map(int, sys.argv[2:4])
    clouds = np.load(
        (WORK / "additional/combined/clouds.npy")
        if os.environ.get("COVERAGE") == "1"
        else (WORK / "clouds.npy")
    )
    sids = list(range(start, end))
    if len(sys.argv) > 4:
        sids = read(WORK / "extra" / sys.argv[4] / "unresolved.json")
    with ProcessPoolExecutor(12) as ex:
        res = list(ex.map(mine, sids, chunksize=8))
    omit = [i for i, t in zip(sids, res) if t is None]
    if omit:
        raise RuntimeError(("missing baseline attempts", len(omit), omit[:8]))
    ranked = [x for x in res if x]
    dest = WORK / "extra" / name
    dest.mkdir(exist_ok=True, parents=True)
    jobs = [j for batch in ranked for j in batch[:3]]
    if start >= 36600:
        assert len(jobs) == len(ranked) == len({r["scene"] for r in jobs})
    save(dest / "jobs.json", jobs)
    save(
        OUT / "receipts" / (name + "-mine.json"),
        dict(start=start, end=end, unresolved=len(ranked), jobs=len(jobs)),
    )
    print(name, len(sids), "unresolved", len(ranked), "requests", len(jobs))


if __name__ == "__main__":
    main()
