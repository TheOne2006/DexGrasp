"""Rebuild every recorded point cloud from the release using the original project sampler."""

import io
import json
import time
import sys
import numpy as np
import h5py
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from common import OUT, STAGE, read, save, sha
from pack import observation, observation_meshes
from partitions import blocks, filename
from DexGrasp.geometry import mesh as sampler


def block(start):
    name = filename(start)
    records = [
        json.loads(line) for line in (STAGE / "scenes" / (name + ".jsonl")).read_text().splitlines()
    ]
    counts = Counter()
    with h5py.File(io.BytesIO((STAGE / "shards" / (name + ".h5")).read_bytes()), "r") as f:
        obs = f["observations"]
        arrays = {
            k: obs[k][:]
            for k in (
                "object_points",
                "scene_points",
                "scene_mask",
                "instance",
                "world_from_object_pose",
            )
        }
        ids = obs["object_id"].asstr()[:]
        for s in records:
            items = [catalog[str(k)] for k in s["assets"]]
            shapes = observation_meshes(s, items)
            for j, item in enumerate(items):
                i = s["observation_begin"] + j
                ref = observation(s, j, shapes)
                assert i == counts["instances"] and ids[i] == item["oid"] and arrays["instance"][i] == j
                assert np.allclose(
                    arrays["world_from_object_pose"][i], s["settled"][j], rtol=0.0, atol=2e-6
                )
                for k in ("object_points", "scene_points", "scene_mask"):
                    if ref[k].tobytes() != arrays[k][i].tobytes():
                        raise ValueError(("point mismatch", s["id"], j, k))
                counts.update(
                    instances=1,
                    object_points=len(ref["object_points"]),
                    mixed_points=len(ref["scene_points"]),
                )
            counts["scenes"] += 1
        assert counts["instances"] == len(ids)
    return counts


def run(workers):
    global catalog
    catalog = read(STAGE / "assets/catalog.json")
    code = sha(sampler.__file__)
    assert code == sha(STAGE / "code/pipeline/DexGrasp/geometry/mesh.py")
    start = time.monotonic()
    totals = Counter()
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        for i, r in enumerate(pool.map(block, blocks()), 1):
            totals.update(r)
            if i % 50 == 0 or i == 1 or i == 1440:
                print(i, totals["instances"], round(time.monotonic() - start, 2), flush=True)
    assert totals["instances"] == read(STAGE / "manifest.json")["summary"]["instances"]
    rec = dict(
        verified_blocks=i,
        **totals,
        matching_masks=totals["instances"],
        byte_mismatches=0,
        sampler_sha256=code,
        seconds=round(time.monotonic() - start, 2),
    )
    save(OUT / "receipts/all-clouds-v2.json", rec)
    print(rec, flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]))
