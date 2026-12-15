"""Quantify support, top occlusion and horizontal neighbourhood per scene instance without altering point clouds."""

import os
import json
import ctypes as ct
import time
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import multiprocessing as mp
import numpy as np
from common import STAGE, WORK, read, arrays
from containers import solids, triangles
from world import transform, mesh
from partitions import filename
from scenes import read_scene

PITCH = 0.00075
CACHE = WORK / "spatial"
WEB = Path(os.environ["WEB"]) / "data" / "spatial"


@lru_cache(1)
def native():
    f = ct.CDLL(str(WORK / "projection.so")).coverage
    f.argtypes = [ct.c_int, ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_double, ct.c_void_p]
    f.restype = ct.c_int
    return f


def raster(parts, pitch=PITCH):
    ptr = np.cumsum([0] + [len(f) for v, f in parts], dtype="i4")
    cv = []
    cf = []
    off = 0
    for v, f in parts:
        cv.append(v)
        cf.append(f + off)
        off += len(v)
    v = np.ascontiguousarray(np.concatenate(cv), "f8")
    f = np.ascontiguousarray(np.concatenate(cf), "i4")
    n = len(parts)
    seen = np.empty((n, n), "i4")
    result = native()(len(v), v.ctypes.data, n, ptr.ctypes.data, f.ctypes.data, pitch, seen.ctypes.data)
    if result != 0:
        raise ValueError(f"raster fault {result}")
    return seen


def shape(o, q):
    z = mesh(STAGE / "assets/objects" / (o["sha"] + ".npz"))
    return transform(z["v"].astype("f8") * (int(o["scale"]) / 100), q), z["f"]


def scene_meshes(s):
    border = [triangles(p) for p in solids(s["bin"])]
    vertices = []
    faces = []
    start = 0
    for v, f in border:
        vertices.append(v)
        faces.append(f + start)
        start += len(v)
    obj = [shape(assets[str(k)], q) for k, q in zip(s["assets"], s["settled"])]
    return [(np.vstack(vertices), np.vstack(faces))] + obj


def side_gap(s, parts):
    # Bins in the world frame. No load-bearing counterpart is counted as a lateral obstruction.
    n = s["n"]
    p = s["physics"]
    low = np.array([v.min(0) for v, f in parts[1:]])
    high = np.array([v.max(0) for v, f in parts[1:]])
    z0 = low[:, 2]
    z1 = high[:, 2]
    h = z1 - z0
    pos = (high[:, :2] + low[:, :2]) * 0.5
    adj = pos[None, :, :] - pos[:, None, :]
    valid = np.minimum(z1[:, None], z1[None, :]) - np.maximum(z0[:, None], z0[None, :]) >= np.minimum(
        0.005, 0.25 * np.minimum(h[:, None], h[None, :])
    )
    np.fill_diagonal(valid, False)
    role = np.zeros(n, "u1")
    for a, b, _ in p["edges"]:
        if 1 <= a <= n and 1 <= b <= n:
            valid[a - 1, b - 1] = valid[b - 1, a - 1] = False
            role[a - 1] |= 1
            role[b - 1] |= 2
    distance = np.array(p["neighbor_mm"])
    result = np.full((n, 4), np.inf, "f4")
    for a, b in zip(*np.nonzero(valid)):
        x = adj[a, b]
        if np.linalg.norm(x) < 1.0e-7:
            continue
        axis = int(abs(x[1]) > abs(x[0]))
        side = 2 * axis + int(x[axis] < 0)
        result[a, side] = min(result[a, side], distance[a, b])
    return result, role


def compute(s):
    parts = scene_meshes(s)
    c = raster(parts)
    if (c[1:].sum(1) <= 0).any():
        raise ValueError(("empty silhouette", s["id"]))
    n = s["n"]
    m = np.zeros((n, 13), "i4")
    m[:, : n + 1] = c[1:]
    sides, roles = side_gap(s, parts)
    return m, sides, roles


def block(start):
    dst = CACHE / f"{start // 50:04d}.npz"
    if dst.exists():
        return 0
    if os.environ.get("SCENE_CACHE"):
        layouts = [read_scene(i) for i in range(start, start + 50)]
    else:
        layouts = [
            json.loads(line)
            for line in (STAGE / "scenes" / (filename(start) + ".jsonl")).read_text().splitlines()
        ]
    assert [s["id"] for s in layouts] == list(range(start, start + 50))
    b = [compute(s) for s in layouts]
    c, g, r = map(np.concatenate, zip(*b))
    arrays(dst, projected=c, gap=g, role=r, counts=np.array([s["n"] for s in layouts], "u1"))
    return len(c)


def launch(start, end, workers):
    global assets
    assets = read(STAGE / "assets/catalog.json")
    CACHE.mkdir(exist_ok=True)
    t = time.monotonic()
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as ex:
        total = 0
        for j, count in enumerate(ex.map(block, range(start, end, 50)), 1):
            total += count
            if j == 1 or j % 20 == 0 or start + 50 * j == end:
                print(j, (end - start) // 50, total, round(time.monotonic() - t, 2), flush=True)


def check():
    # Exact orthographic test for an overlap, a wall and two separate heights.
    def square(x0, y0, x1, y1, z):
        return np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]], float), np.array(
            [[0, 1, 2], [0, 2, 3]]
        )

    c = raster([square(7, 0, 9, 10, 3), square(0, 0, 10, 10, 1), square(0, 0, 5, 10, 2)], 1)
    assert np.array_equal(c, [[0, 0, 0], [20, 30, 50], [0, 0, 50]]), c
    print("analytic silhouette occlusion and depth check passed", flush=True)


if __name__ == "__main__":
    check()
    launch(*map(int, sys.argv[1:]))
