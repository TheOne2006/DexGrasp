"""Use signed distances of the actual convex parts to compact placements and audit clearances."""

import mujoco as mj
import numpy as np
from placement import Reject


def extents(m, d):
    A = d.geom_xmat.reshape(-1, 3, 3)
    center = d.geom_xpos + (A @ m.geom_aabb[:, :3, None]).squeeze(-1)
    half = (np.abs(A) @ m.geom_aabb[:, 3:, None]).squeeze(-1)
    return center, half


def distance(m, d, a, b, cache, limit=0.25):
    center, half = cache
    if not len(a) or not len(b):
        return limit
    box = np.abs(center[a, None] - center[b]) - half[a, None] - half[b]
    lb = np.maximum(box, 0.0)
    lb = np.sqrt(np.sum(lb * lb, 2)).ravel()
    best = limit
    for j in np.argsort(lb):
        if lb[j] > max(0.0, best) + 1e-7:
            break
        i, k = divmod(j, len(b))
        g = mj.mj_geomDistance(m, d, a[i], b[k], max(best, 1e-5), None)
        if np.isfinite(g):
            best = min(best, g)
    return best


def measure(m, d, kind, n):
    ext = extents(m, d)
    ids = [np.flatnonzero(kind == i) for i in range(1, n + 1)]
    pairs = np.zeros((n, n))
    wall = np.flatnonzero(kind == -1)
    dw = []
    for i, a in enumerate(ids):
        dw.append(distance(m, d, a, wall, ext, 1.5) * 1000)
        for j in range(i):
            pairs[i, j] = pairs[j, i] = distance(m, d, a, ids[j], ext, 1.5) * 1000
    return dict(neighbor_mm=pairs.round(3).tolist(), wall_mm=np.round(dw, 3).tolist())


def tighten(scene, m, d, kind):
    op = scene["requested"]
    if op == "pile" or scene["p"] < 0.34 or scene["bin"].get("divide_axes"):
        return
    gap = 0.00035 + 0.08 * (1 - scene["p"]) ** 2
    anchor_count = {"single": 2, "lean": 2, "bridge": 3, "chain": 3, "wedge": 3, "fan": 3}.get(op, 1)
    q = d.qpos.reshape(-1, 7)
    origin = q.copy()
    for i in range(anchor_count, scene["n"]):
        if op == "cluster" and i == 3:
            continue
        indices = np.flatnonzero(kind == i + 1)
        other = np.flatnonzero((kind >= 1) & (kind < i + 1))
        base = 0
        if op == "line":
            base = i - 1
        if op == "cluster" and i > 3:
            base = 3
        if op == "grid":
            col = {4: 2, 6: 3, 8: 4, 9: 3, 12: 4}[scene["n"]]
            base = i - 1 if i % col else i - col
        delta = q[base, :2] - q[i, :2]
        if op in ("line", "grid"):
            delta[np.argmin(abs(delta))] = 0
        target_dist = np.linalg.norm(delta)
        if target_dist < 0.001:
            continue
        direction = delta / target_dist
        moved = 0.0
        for _ in range(14):
            mj.mj_fwdPosition(m, d)
            g = distance(m, d, indices, other, extents(m, d), 0.28)
            if g < -0.0001:
                raise Reject("packing collision")
            step = min(g - gap, target_dist * 0.89 - moved)
            if step < 0.0002:
                break
            q[i, :2] += step * direction
            moved += step
    mj.mj_forward(m, d)
    scene["compact_mm"] = np.round(np.linalg.norm(q[:, :2] - origin[:, :2], axis=1) * 1e3, 3).tolist()
    scene["release"] = q.tolist()
