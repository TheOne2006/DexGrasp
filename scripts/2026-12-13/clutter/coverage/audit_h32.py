"""Verify every h32 label by querying all 32 palm points against an independent AABB hierarchy."""

import ctypes as ct
import io
import sys
import time
from functools import lru_cache
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor
from common import STAGE, OUT, WORK, read, save
from partitions import blocks, filename
import h5py
import numpy as np


@lru_cache(1)
def native():
    f = ct.CDLL(str(WORK / "surface_distance.so")).nearest
    f.argtypes = [ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_int, ct.c_void_p]
    f.restype = ct.c_int
    return f


def query(vertices, faces, points):
    v = np.ascontiguousarray(vertices, dtype="f8")
    tri = np.ascontiguousarray(faces, dtype="i4")
    q = np.ascontiguousarray(points, dtype="f8").reshape(-1, 3)
    dst = np.empty(len(q), "f8")
    assert v.shape[1] == 3 and tri.shape[1] == 3 and (tri >= 0).all() and (tri < len(v)).all()
    err = native()(
        v.ctypes.data, len(v), tri.ctypes.data, len(tri), q.ctypes.data, len(q), dst.ctypes.data
    )
    assert not err and np.isfinite(dst).all()
    return dst


def block(start):
    with h5py.File(io.BytesIO((STAGE / "shards" / (filename(start) + ".h5")).read_bytes())) as h:
        g = h["grasps"]
        o = h["observations"]
        ref = g["observation_index"][:]
        keys = o["source_mesh_sha256"][:][ref]
        scale = o["scale_code"][:][ref].astype("f8") * 0.01
        return keys, scale, g["R"][:, 1], g["t"][:, 1], g["h32"][:, 0]


def evaluate(segment):
    tag = mesh_ids[segment[0]].decode()
    z = order[segment[0] : segment[1]]
    # Transform from the measured wrist grid to the unscaled geometry using labels only.
    rot = rotations[z].astype(float) @ calibration.T
    normalized = (palm[None] @ rot.swapaxes(1, 2) + translations[z, None, :]) / scales[z, None, None]
    with np.load(io.BytesIO((STAGE / "assets/objects" / (tag + ".npz")).read_bytes())) as p:
        d = query(p["v"], p["f"], normalized)
    recovered = d.reshape(-1, 32).mean(1) * scales[z]
    return z, recovered


def main(workers):
    global order, mesh_ids, scales, rotations, translations, values, calibration, palm
    t = time.monotonic()
    test = query(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
        [[0, 1, 2], [0, 0, 1]],
        [[0.2, 0.2, 3.0], [-1, -1, 0], [1, 1, 0], [0, 0, 0]],
    )
    assert np.allclose(test, [3.0, 2.0**0.5, 0.5**0.5, 0.0], atol=1e-13, rtol=0)
    calibration = np.asarray(read(STAGE / "hand/hand_spec.json")["official_from_grasp_rotation"])
    palm = np.array(
        [
            [0.026, -0.025 + (j + 0.5) * 0.0125, 0.025 + (k + 0.5) * 0.00625]
            for j in range(4)
            for k in range(8)
        ]
    )
    with ProcessPoolExecutor(16, mp_context=get_context("fork")) as pool:
        keys, scales, rotations, translations, values = map(
            np.concatenate, zip(*pool.map(block, blocks()))
        )
    order = np.argsort(keys)
    mesh_ids = keys[order]
    ix = np.r_[0, np.nonzero(mesh_ids[1:] != mesh_ids[:-1])[0] + 1, len(keys)]
    assert len(keys) == read(STAGE / "manifest.json")["summary"]["positive"]
    print("loaded", len(keys), len(ix) - 1, round(time.monotonic() - t, 1), flush=True)
    peak = 0.0
    total = 0
    exact = np.full(len(keys), np.nan, "f8")
    with ProcessPoolExecutor(workers, mp_context=get_context("fork")) as pool:
        for j, (ind, recovered) in enumerate(pool.map(evaluate, zip(ix[:-1], ix[1:]), chunksize=6), 1):
            peak = max(peak, float(abs(recovered - values[ind]).max()))
            total += len(ind)
            exact[ind] = recovered
            if j % 2000 == 0:
                print(j, total, peak, round(time.monotonic() - t, 1), flush=True)
    assert total == len(keys)
    assert np.isfinite(exact).all()
    error = abs(exact - values)
    np.savez(WORK / "h32-comparison.npz", legacy=values.astype("f4"), analytic=exact)
    results = dict(
        verified=total,
        nearest_surface_queries=32 * total,
        meshes=len(ix) - 1,
        mean_h32_error_m=float(error.mean()),
        max_h32_error_m=peak,
        percentiles_m=np.percentile(error, [50, 90, 99, 99.9, 99.99]).tolist(),
        over_1um=int(sum(error > 1e-6)),
        over_10um=int(sum(error > 1.0e-5)),
        over_100um=int(sum(error > 1.0e-4)),
        elapsed=round(time.monotonic() - t, 1),
    )
    save(OUT / "receipts/all-h32-v2.json", results)
    print(results)
    if results["over_1um"]:
        print("Run depth_differences.py for", results["over_1um"], "rows over one micrometre")


if __name__ == "__main__":
    main(int(sys.argv[1]))
