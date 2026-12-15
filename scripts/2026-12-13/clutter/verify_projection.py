"""Independent NumPy check of the visual-surface z-buffer on complete object silhouettes."""

import io
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from common import STAGE, OUT, save, read
from scenes import read_scene
import spatial


def validate(sid):
    scene = read_scene(sid)
    surfaces = spatial.scene_meshes(scene)
    pitch = spatial.PITCH
    pts = np.concatenate([v for v, f in surfaces])
    lo = np.floor(np.min(pts[:, :2], 0) / pitch).astype(int) - 2
    hi = np.ceil(np.max(pts[:, :2], 0) / pitch).astype(int) + 2
    sz = hi - lo
    depth = np.full((len(surfaces), sz[1], sz[0]), -np.inf, dtype="f4")
    for layer, (v, f) in enumerate(surfaces):
        p = v.copy()
        p[:, :2] = v[:, :2] / pitch - lo - 0.5
        shape = p[f]
        orig = shape[:, 0]
        tri = shape[:, 1:, :] - orig[:, None, :]
        det = tri[:, 0, 0] * tri[:, 1, 1] - tri[:, 0, 1] * tri[:, 1, 0]
        start = np.ceil(shape[:, :, :2].min(1)).astype(int)
        end = np.floor(shape[:, :, :2].max(1)).astype(int)
        valid = np.flatnonzero((abs(det) > 1.0e-10) & (end >= start).all(1))
        for k in valid:
            x0, y0 = start[k]
            x1, y1 = end[k] + 1
            xs = np.arange(x0, x1) - orig[k, 0]
            ys = (np.arange(y0, y1) - orig[k, 1])[:, None]
            mat = tri[k]
            u = (mat[1, 1] * xs - mat[1, 0] * ys) / det[k]
            w = (mat[0, 0] * ys - mat[0, 1] * xs) / det[k]
            inside = (u >= -1.0e-10) & (w >= -1.0e-10) & (u + w <= 1.0 + 1.0e-10)
            h = np.where(inside, orig[k, 2] + u * mat[0, 2] + w * mat[1, 2], -np.inf)
            cur = depth[layer, y0:y1, x0:x1]
            np.maximum(cur, h, out=cur)
    top = depth.argmax(0)
    ref = np.array([np.bincount(top[np.isfinite(d)], minlength=len(depth)) for d in depth[1:]])
    with np.load(io.BytesIO((spatial.CACHE / f"{sid // 50:04d}.npz").read_bytes())) as z:
        begin = sum(map(int, z["counts"][: sid % 50]))
        n = scene["n"]
        stored = z["projected"][begin : begin + n, : n + 1]
    delta = np.abs(ref - stored)
    assert delta.max() <= 1, (sid, delta.max())
    return dict(
        id=sid, pixels=int(ref.sum()), error=int(delta.sum()), peak=int(delta.max()), instances=n
    )


if __name__ == "__main__":
    spatial.assets = read(STAGE / "assets/catalog.json")
    sample = [
        0,
        2,
        4,
        7,
        10,
        13,
        16,
        6021,
        12008,
        12088,
        15184,
        19716,
        23011,
        26681,
        32224,
        36002,
        37779,
        43004,
        49103,
        54757,
        56851,
        57673,
        57850,
        58319,
        59999,
        60052,
        60053,
        66288,
        66289,
        71070,
        71071,
        71999,
    ]
    t = time.time()
    with ProcessPoolExecutor(12) as pool:
        results = list(pool.map(validate, sample))
    receipt = dict(
        scenes=len(results),
        instances=sum(r["instances"] for r in results),
        reference_pixels=sum(r["pixels"] for r in results),
        max_abs_pixel_error=max(r["peak"] for r in results),
        total_pixel_errors=sum(r["error"] for r in results),
    )
    print(receipt, round(time.time() - t, 2))
    save(OUT / "receipts/projection-reference.json", dict(**receipt, checks=results))
