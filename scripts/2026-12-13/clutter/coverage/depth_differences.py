"""Explain sub-millimetre differences between the project label and an independent triangle oracle."""

import h5py
import trimesh
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from common import OUT, WORK, STAGE, read, save
from partitions import blocks, filename
from audit_h32 import query
from world import rotation
from DexGrasp.geometry.palm_depth import PalmSurfaceDepth


def check(index):
    block = np.searchsorted(offset, index, side="right") - 1
    tag = ids[block]
    k = int(index - offset[block])
    with h5py.File(STAGE / "shards" / (tag + ".h5"), "r") as f:
        g = f["grasps"]
        o = f["observations"]
        pos = int(g["observation_index"][k])
        trial = int(g["attempt_index"][k])
        sid = o["scene_id"].asstr()[pos][1:]
        digest = o["source_mesh_sha256"].asstr()[pos]
        scale = float(o["scale_code"].asstr()[pos]) / 100
        obj = o["world_from_object_pose"][pos]
        t = g["t"][k, 1].astype(float)
        label = float(g["h32"][k, 0])
        assert label == float(legacy[index])
        name = g["candidate_id"].asstr()[k]
    with h5py.File(STAGE / "rollouts" / (tag + ".h5"), "r") as h:
        ctrl = h[sid]["ctrl"][trial, 1]
    R = rotation(obj[3:]).as_matrix().T @ rotation(ctrl[3:7]).as_matrix()
    with np.load(STAGE / "assets/objects" / (digest + ".npz")) as inp:
        v = inp["v"].astype(float)
        f = inp["f"]
    scaled = PalmSurfaceDepth(v * scale, f, 1.0)
    original = float(np.float32(scaled.measure(R, t)))
    assert original == label, (index, original, label)
    pts = scaled.palm @ R.T + t
    mesh = trimesh.Trimesh(v, f, process=False)
    exact = float(query(v, f, pts / scale).mean() * scale)
    high = float(trimesh.proximity.closest_point_naive(mesh, pts / scale)[1].mean() * scale)
    standard = float(trimesh.proximity.closest_point_naive(scaled.mesh, pts)[1].mean())
    assert abs(exact - analytic[index]) < 1.0e-7
    return dict(
        shard=tag,
        grasp_index=k,
        candidate_id=name,
        label_m=label,
        project_recomputed_m=original,
        alternative_m=exact,
        scaled_bruteforce_m=standard,
        unit_bruteforce_rescaled_m=high,
        scale=scale,
        project_minus_geometric_um=(original - exact) * 1e6,
        unit_bruteforce_error_um=abs(exact - high) * 1e6,
    )


def main():
    global ids, offset, legacy, analytic
    ids = [filename(k) for k in blocks()]
    offset = np.cumsum(
        [0] + [read(WORK / "audit" / (tag + ".json"))["totals"]["positive"] for tag in ids]
    )
    with np.load(WORK / "h32-comparison.npz", allow_pickle=False) as x:
        legacy = x["legacy"]
        analytic = x["analytic"]
    assert len(legacy) == offset[-1]
    choices = np.where(abs(legacy - analytic) > 1e-6)[0]
    with ProcessPoolExecutor(8) as pool:
        out = list(pool.map(check, choices.tolist()))
    rec = read(OUT / "receipts/all-h32-v2.json")
    assert len(out) == rec["over_1um"]
    rec.update(
        reviewed_rows=out,
        reproduced_canonical=sum(a["label_m"] == a["project_recomputed_m"] for a in out),
        trimesh=trimesh.__version__,
        max_scaled_bruteforce_error_um=max(
            abs(a["label_m"] - a["scaled_bruteforce_m"]) * 1.0e6 for a in out
        ),
        max_rescaled_oracle_error_um=max(a["unit_bruteforce_error_um"] for a in out),
    )
    save(OUT / "receipts/checked-depth-v2.json", rec)
    print({k: v for k, v in rec.items() if k != "reviewed_rows"})
    print(sorted(out, key=lambda r: -abs(r["project_minus_geometric_um"]))[0])


if __name__ == "__main__":
    main()
