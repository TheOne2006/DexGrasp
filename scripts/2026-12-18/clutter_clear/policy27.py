"""Clear60. No history, physics, randomness outside the provided object seed, or stored visibility."""
import ctypes as ct
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from containers import solids, triangles

ROOT = Path(__file__).resolve().parent
V2 = Path(os.environ["V2"])
ARMS = ("Random", "Visibility", "E2-Max", "E2-Mean10")
PITCH = 0.00075


@lru_cache(1)
def _coverage():
    fn = ct.CDLL(str(Path(os.environ["CLEAR_NATIVE"]) / "projection27.so")).coverage
    fn.argtypes = [ct.c_int, ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_double, ct.c_void_p]
    fn.restype = ct.c_int
    return fn


@lru_cache(1)
def _catalog():
    return json.loads((V2 / "assets/catalog.json").read_bytes())


@lru_cache(48)
def _mesh(asset):
    o = _catalog()[str(asset)]
    with np.load(V2 / "assets/objects" / (o["sha"] + ".npz"), allow_pickle=False) as z:
        return z["v"].astype(np.float64) * (int(o["scale"]) / 100), z["f"].astype(np.int32)


@lru_cache(32)
def _border(key):
    parts = [triangles(part) for part in solids(json.loads(key))]
    offsets = np.cumsum([0] + [len(v) for v, _ in parts])
    return np.vstack([v for v, _ in parts]), np.vstack([f + i for i, (_, f) in zip(offsets, parts)])


def _ids(active):
    a = np.asarray(active)
    if a.ndim != 1 or not 1 <= a.size <= 12 or a.dtype.kind != "b":
        raise ValueError("active must be a bool vector in original slot order")
    return np.flatnonzero(a)


def projected(scene, poses, active):
    """Rows and owner columns retain original identities, including gaps left by removals."""
    ids = _ids(active)
    n = len(active)
    pose = np.asarray(poses, np.float64)
    if n != scene["n"] or len(scene["assets"]) != n or pose.shape != (n, 7):
        raise ValueError("scene, pose or original slot count mismatch")
    full = np.zeros((n, n + 1), dtype=np.int32)
    if not len(ids):
        return full
    valid = pose[ids]
    if not np.isfinite(valid).all() or (np.abs(np.linalg.norm(valid[:, 3:], axis=1) - 1) > 1e-4).any():
        raise ValueError("invalid active pose")
    parts = [_border(json.dumps(scene["bin"], sort_keys=True))]
    for slot, q in zip(ids, valid):
        v, f = _mesh(scene["assets"][slot])
        parts.append((Rotation.from_quat(q[3:], scalar_first=True).apply(v) + q[:3], f))
    xyz = np.ascontiguousarray(np.vstack([v for v, _ in parts]), np.float64)
    off = np.cumsum([0] + [len(v) for v, _ in parts])
    faces = np.ascontiguousarray(np.vstack([f + i for i, (_, f) in zip(off, parts)]), np.int32)
    ptr = np.cumsum([0] + [len(f) for _, f in parts], dtype=np.int32)
    m = len(parts)
    seen = np.zeros((m, m), np.int32)
    rc = _coverage()(len(xyz), xyz.ctypes.data, m, ptr.ctypes.data,
                     faces.ctypes.data, PITCH, seen.ctypes.data)
    if rc or (seen[1:].sum(axis=1) <= 0).any():
        raise RuntimeError(f"projection failed or empty silhouette, rc={rc}")
    full[np.ix_(ids, np.r_[0, ids + 1])] = seen[1:]
    return full


def visibility(scene, poses, active):
    counts = projected(scene, poses, active)
    total = counts.sum(axis=1)
    return np.divide(counts.diagonal(offset=1), total,
                     out=np.zeros(len(active), np.float64), where=total > 0)


def plan(arm, active, visibility, seed):
    ids = _ids(active)
    if arm not in ARMS or not ids.size:
        raise ValueError("unknown policy or no active objects")
    if arm == "Random":
        if not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("expected non-negative independent seed")
        rng = np.random.Generator(np.random.PCG64(int(seed)))
        return ids[[rng.integers(len(ids))]]
    if arm == "Visibility":
        v = np.asarray(visibility, np.float64)
        if v.shape != (len(active),) or not ((v[ids] >= 0) & (v[ids] <= 1)).all():
            raise ValueError("missing or invalid visibility")
        return ids[[v[ids].argmax()]]
    return ids


def choose(arm, slots, scores):
    """Scores are native probabilities. No sigmoid, exploration quota, dedup or binning."""
    s, p = np.asarray(slots), np.asarray(scores)
    if (arm not in ARMS or s.ndim != 1 or not 1 <= s.size <= 12 or s.dtype.kind not in "iu"
            or np.any((s < 0) | (s >= 12)) or np.unique(s).size != s.size
            or (arm in ARMS[:2] and s.size != 1)):
        raise ValueError("invalid planned slots")
    if p.shape != (s.size, 100) or p.dtype.kind != "f" or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("expected 100 finite E2 probabilities per slot")
    # Sort in float64 for mean, so tied multisets always give the same object score.
    values = (np.sort(p.astype(np.float64), axis=1)[:, -10:].mean(axis=1)
              if arm == "E2-Mean10" else p.max(axis=1))
    i = np.lexsort((s, -values))[0]
    return int(s[i]), int(p[i].argmax())
