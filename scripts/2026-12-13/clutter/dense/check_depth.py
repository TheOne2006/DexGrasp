"""Compare the accelerated nearest-surface implementation to shards produced by PalmSurfaceDepth."""

import sys, json, time
from pathlib import Path
import numpy as np
import h5py

from common import save, sha, read, WORK
from engine import J
from labels import A, nearest32, surface


def compare(p):
    with h5py.File(p) as f:
        o = f["observations"]
        h = o["source_mesh_sha256"].asstr()[:]
        scale = o["scale_code"].asstr()[:]
        g = f["grasps"]
        ref = g["observation_index"][:]
        wrist = g["R"][:, 1].astype("f8") @ A.T
        t = g["t"][:, 1].astype("f8")
        values = g["h32"][:, 0]
    recovered = np.empty(len(values))
    for i in np.unique(ref):
        mask = ref == i
        v, tri = surface(dict(sha=h[i], scale=scale[i]))
        recovered[mask] = nearest32(v, tri, wrist[mask], t[mask])
    return abs(recovered - values)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    selected = sorted(root.glob("delta-train-*.h5"))
    t = time.monotonic()
    errors = np.concatenate([compare(p) for p in selected])
    report = dict(
        reference="Trimesh PalmSurfaceDepth",
        inputs="stored float32 R and translation",
        examples=len(errors),
        shards=[p.name for p in selected],
        max_error_m=float(errors.max()),
        mean_error_m=float(errors.mean()),
        p99_m=float(np.quantile(errors, 0.99)),
        elapsed=time.monotonic() - t,
        native=sha(WORK / "surface_distance.so"),
    )
    print(report)
    assert len(errors) > 1000 and errors.max() < 1e-5
    save(J / "reports/depth-check.json", report)
