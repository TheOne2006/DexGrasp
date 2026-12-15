"""Make stable-pose proposals for new meshes from the project pose file and hull facets."""

from pathlib import Path
import os
import json
import time
import sys
import io
import gzip
import math
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation as R
from common import read, save, WORK
from inventory import X, V
from layout_index import patch

F = Path(os.environ["FWORK"])


def alignment(n):
    down = np.array([0.0, 0.0, -1.0])
    cross = np.cross(n, down)
    angle = math.atan2(float(np.linalg.norm(cross)), float(n @ down))
    if np.linalg.norm(cross) < 1e-8:
        return R.from_rotvec([angle, 0, 0])
    return R.from_rotvec(cross / np.linalg.norm(cross) * angle)


def rotations(o, cv):
    front = []
    p = Path(o["root"]) / "info/tabletop_pose.json"
    if p.is_file():
        values = read(p)
        for q in values[:12] if isinstance(values, list) else []:
            if (
                isinstance(q, list)
                and len(q) == 7
                and np.isclose(np.linalg.norm(q[3:]), 1.0, atol=0.002)
            ):
                front.append(R.from_quat(q[3:], scalar_first=True))
    hull = ConvexHull(cv)
    pts = cv[hull.simplices]
    area = np.linalg.norm(np.cross(pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0]), axis=1)
    for idx in np.argsort(-area)[:80]:
        n = hull.equations[idx, :3]
        q = alignment(n)
        if all(q.as_matrix()[2] @ u.as_matrix()[2] < 0.954 for u in front):
            front.append(q)
        if len(front) >= 9:
            break
    return front


def profile(o):
    src = WORK / "meshes" / (o["sha"] + ".npz")
    if not src.exists():
        return {"oid": o["oid"], "error": "not_prepared"}
    try:
        with np.load(io.BytesIO(src.read_bytes())) as z:
            cv = z["cv"].astype("f8")
            V = z["v"].astype("f8")
            count = len(z["vol"])
        dimension = np.ptp(V, 0).max()
        scales = sorted([5, 8, 11, 14, 17, 20], key=lambda k: abs(k / 100 * dimension - 0.107))
        options = []
        for j, r in enumerate(rotations(o, cv)):
            x = r.apply(cv)
            # Align the long footprint axis without changing the contact-plane normal.
            angle = -math.atan2(*np.linalg.eigh(np.cov(x[:, :2].T))[1][:, -1][::-1])
            r = R.from_rotvec([0.0, 0.0, angle]) * r
            x = r.apply(cv)
            lo = x.min(0)
            hi = x.max(0)
            if abs(r.apply(V)[:, 2].min() - lo[2]) * 0.1 > 0.003:
                continue
            d = hi - lo
            if d.min() < 0.0001:
                continue
            u = patch(x[x[:, 2] < lo[2] + 0.018], d)
            top = patch(x[x[:, 2] > hi[2] - 0.018], d)
            options.append(
                dict(
                    j=j,
                    rot=r.as_quat(scalar_first=True).tolist(),
                    d=d.tolist(),
                    mid=((lo + hi) / 2).tolist(),
                    top=top,
                    bottom=u,
                )
            )
        if not options:
            return dict(oid=o["oid"], error="no_valid_pose")
        options.sort(
            key=lambda r: -r["bottom"] + min(r["d"][2], 2) * 0.12 + max(0.0, 0.08 - r["d"][2]) * 0.6
        )
        opts = []
        for factor in scales:
            valid = []
            for r in options:
                d = np.array(r["d"]) * (factor / 100)
                if d.min() < 0.0035 or d.max() > 0.29 or d.max() < 0.038:
                    continue
                valid.append(
                    {
                        **r,
                        "d": d.round(7).tolist(),
                        "mid": (np.array(r["mid"]) * (factor / 100)).round(8).tolist(),
                    }
                )
            if valid:
                opts.append(dict(scale=f"{factor:03d}", poses=valid[:6]))
            if len(opts) == 2:
                break
        if not opts:
            return dict(oid=o["oid"], error="outside_usable_scales")
        return dict(oid=o["oid"], sha=o["sha"], n=count, options=opts)
    except (ValueError, KeyError, TypeError, QhullError, OSError) as e:
        return dict(oid=o["oid"], error=str(e)[:150])


def analyze(items, label, workers):
    active = []
    errors = []
    start = time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        for n, x in enumerate(pool.map(profile, items, chunksize=5), 1):
            if "error" in x:
                errors.append(x)
            else:
                active.append(x)
            if n % 500 == 0:
                print(n, len(items), len(errors), round(time.monotonic() - start, 1), flush=True)
    with gzip.open(X / f"profiles/{label}.json.gz", "wt", compresslevel=3) as g:
        json.dump(active, g, separators=(",", ":"))
    save(X / f"profiles/{label}-errors.json", errors)
    print(
        label, len(active), len(errors), Counter(r["error"] for r in errors).most_common(8), flush=True
    )


if __name__ == "__main__":
    from inventory import get_lists

    done = {
        rec[0]: rec[1]
        for rec in read(
            X / ("conversion.json" if (X / "conversion.json").exists() else "conversion-progress.json")
        )
        if rec[2] > 0
    }
    label = sys.argv[1]
    seen = {r["oid"] for r in read(V / "assets/catalog.json").values()}
    tasks = [
        dict(r, sha=done[r["oid"]])
        for r in get_lists()
        if r["oid"] in done
        and r["oid"] not in seen
        and (r["official"] == "extra") == (label == "extra")
    ]
    analyze(tasks, label, int(sys.argv[2]))
