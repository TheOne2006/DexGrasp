"""Normalize each mesh once, keeping the original decomposed collision hulls in object units."""

import argparse
import hashlib
import io
import time
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import trimesh
from common import OUT, ROOTS, WORK, arrays, read, save
from scipy.spatial import ConvexHull

store = WORK / "meshes"


def convert(o):
    digest = o["sha"]
    prefix = store / digest
    if prefix.with_suffix(".json").exists():
        return read(prefix.with_suffix(".json"))
    root = Path(o["root"]) if o.get("root") else ROOTS[o["dataset"]] / o["oid"]

    def load(path):
        raw = path.read_bytes()
        geo = trimesh.load(io.BytesIO(raw), file_type="obj", force="mesh", process=False)
        return hashlib.sha256(raw).hexdigest(), geo

    try:
        sha0, visual = load(root / "mesh/simplified.obj")
        if sha0 != digest:
            return dict(sha=digest, error="mesh_identity", oid=o["oid"])
        pieces = sorted((root / "urdf/meshes").glob("convex_piece_*.obj"))
        if not pieces:
            raise ValueError("no_convex_decomposition")
        hulls = []
        volume = []
        sources = []
        for path in pieces:
            hs, geo = load(path)
            points = np.unique(np.asarray(geo.vertices, dtype="f4"), axis=0)
            hull = ConvexHull(points)
            if hull.volume < 1.0e-12:
                raise ValueError("degenerate_hull")
            hulls.append(points[hull.vertices])
            volume.append(hull.volume)
            sources.append(hs)
        V = np.asarray(visual.vertices, dtype="f4")
        F = np.asarray(visual.faces, dtype="i4")
        cv = np.concatenate(hulls)
        if (
            not np.isfinite(cv).all()
            or not np.isfinite(V).all()
            or len(F) < 4
            or F.min() < 0
            or F.max() >= len(V)
        ):
            raise ValueError("invalid_mesh")
        if np.max(abs(np.array([cv.min(0), cv.max(0)]) - visual.bounds)) > 0.15:
            raise ValueError("collision_visual_bounds")
        data = dict(
            sha=digest,
            n=len(hulls),
            vertices=len(V),
            volume=round(sum(volume), 8),
            bounds=visual.bounds.tolist(),
            collision_sha256=sources,
        )
        arrays(
            prefix.with_suffix(".npz"),
            v=V,
            f=F,
            cv=cv,
            offset=np.cumsum([0] + [len(h) for h in hulls]),
            vol=np.array(volume),
        )
        save(prefix.with_suffix(".json"), data)
        return data
    except Exception as exc:
        return dict(sha=digest, oid=o["oid"], error=type(exc).__name__ + ":" + str(exc)[:140])


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--workers", type=int, default=14)
    a.add_argument("--sample", action="store_true")
    args = a.parse_args()
    store.mkdir(exist_ok=True)
    if args.sample:
        files = sorted((WORK / "bank").glob("*.json"))
        meta = [v for p in [files[0], files[-1]] for v in read(p)["meta"]]
    else:
        meta = read(WORK / "bank.json")
    unique = list({o["sha"]: o for o in meta}.values())
    good = []
    errors = []
    start = time.monotonic()
    with ProcessPoolExecutor(args.workers) as pool:
        for i, r in enumerate(pool.map(convert, unique, chunksize=4)):
            (errors if "error" in r else good).append(r)
            if (i + 1) % 200 == 0:
                print(i + 1, len(unique), len(errors), round(time.monotonic() - start, 1), flush=True)
    print(
        "unique, eligible",
        len(unique),
        len(good),
        "hulls",
        Counter(x["n"] for x in good).most_common(10),
        "errors",
        errors[:2],
    )
    if not args.sample:
        save(OUT / "receipts/mesh_exclusions.json", errors)
        save(WORK / "meshes.json", good)
