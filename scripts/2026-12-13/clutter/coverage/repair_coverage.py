"""Reconstruct missing visuals from the original mesh and re-decompose misaligned collision assemblies."""

from pathlib import Path
import io
import time
import sys
import numpy as np
import trimesh
from concurrent.futures import ProcessPoolExecutor
from inventory import X, probe
from common import read, save

sys.path.insert(0, str(X / "tool"))
from mesh_bank import convert
from profile_objects import profile
import coacd
import fast_simplification


def repair(o):
    uid = o["oid"]
    vpath = X / "corrected" / uid
    raw_path = Path(o["root"]) / "mesh/simplified.obj"
    proof = {"oid": uid}
    if not raw_path.exists():
        if uid not in missing or "failed" in missing[uid]:
            return {"oid": uid, "error": "missing_original"}
        original = missing[uid]
        geometry = Path(original["file"])
        if original["format"] == "glb":
            sc = trimesh.load(
                io.BytesIO(geometry.read_bytes()), file_type="glb", force="scene", process=False
            )
            v = sc.to_geometry()
            # Match the normalized asset scale convention; use the original scene transforms.
            v.apply_translation(-v.bounding_box.centroid)
            v.apply_scale(1.0 / np.linalg.norm(v.vertices, axis=1).max())
        else:
            v = trimesh.load(geometry, force="mesh", process=False)
        v.merge_vertices(merge_tex=True, merge_norm=True)
        if len(v.faces) > 5000:
            p, f = fast_simplification.simplify(
                np.array(v.vertices, dtype="f8"), np.array(v.faces, dtype="i4"), target_count=4000
            )
            v = trimesh.Trimesh(p, f, process=True)
        v.visual = trimesh.visual.ColorVisuals(v)
        raw = trimesh.exchange.obj.export_obj(
            v, include_normals=False, include_texture=False, include_color=False, digits=9
        ).encode()
        proof.update({k: val for k, val in original.items() if k not in ("file",)})
        proof["mesh_source"] = original["format"]
    else:
        raw = raw_path.read_bytes()
        v = trimesh.load(io.BytesIO(raw), file_type="obj", force="mesh", process=True)
        proof["mesh_source"] = "original_simplified"
    if not len(v.faces) or not np.isfinite(v.vertices).all():
        raise ValueError(uid)
    vpath.mkdir(parents=True, exist_ok=True)
    (vpath / "mesh").mkdir(exist_ok=True)
    (vpath / "mesh/simplified.obj").write_bytes(raw)
    coacd.set_log_level("error")
    parts = coacd.run_coacd(
        coacd.Mesh(np.array(v.vertices, dtype="f8"), np.array(v.faces, dtype="i4")),
        threshold=0.036,
        max_convex_hull=48,
        preprocess_mode="auto",
        preprocess_resolution=48,
        resolution=1500,
        mcts_nodes=12,
        mcts_iterations=100,
        mcts_max_depth=3,
        merge=True,
        decimate=True,
        max_ch_vertex=96,
        seed=1213,
    )
    output = vpath / "urdf/meshes"
    output.mkdir(parents=True, exist_ok=True)
    for i, (points, faces) in enumerate(parts):
        g = trimesh.Trimesh(vertices=points, faces=faces, process=False)
        g.export(output / f"convex_piece_{i:03d}.obj")
    new = probe({**{k: v for k, v in o.items() if k not in ("reason", "exclude")}, "root": str(vpath)})
    z = convert(new)
    proof.update(sha=new["sha"], geom=new["geom"], n=z.get("n", 0), root=str(vpath))
    if "error" in z:
        proof.update(error=z["error"])
    else:
        res = profile(new)
        proof["profile"] = res
    return proof


if __name__ == "__main__":
    missing = {q["uid"]: q for q in read(X / "retrieval.json")}
    failed = {q[0] for q in read(X / "conversion.json") if not q[2]}
    rows = [o for o in read(X / "roster.json") if o["oid"] in failed]
    assert len(missing) == 15
    t = time.time()
    out = []
    with ProcessPoolExecutor(10) as ex:

        def safe(o):
            try:
                return repair(o)
            except Exception as exc:
                return dict(oid=o["oid"], error=str(exc)[:170])

        for item in ex.map(safe, rows):
            out.append(item)
            print(
                len(out),
                item["oid"],
                item.get("n"),
                item.get("error"),
                round(time.time() - t, 1),
                flush=True,
            )
            save(X / "corrected.json", out)
