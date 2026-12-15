"""Build object-local inputs for the coverage expansion. One preferred scale and one alternative, independent of model scores."""

import io
import os
import time
import gzip
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import trimesh
import numpy as np
from common import WORK, read, save, sha, token, CKPT
from inventory import X
from DexGrasp.geometry.mesh import sample_surface

F = Path(os.environ["FWORK"])
FO = Path(os.environ["FOUT"])


def entry(o):
    oid = o["oid"]
    chosen = profiles.get(oid)
    if oid in failed:
        p = X / "corrected" / oid / "mesh/simplified.obj"
        if not p.exists():
            return None
        digest = sha(p)
        v = trimesh.load(io.BytesIO(p.read_bytes()), file_type="obj", force="mesh", process=False)
        xyz, faces = np.asarray(v.vertices), np.asarray(v.faces)
    else:
        digest = o["sha"]
        with np.load(io.BytesIO((WORK / "meshes" / (digest + ".npz")).read_bytes())) as z:
            xyz, faces = z["v"], z["f"]
    a = [x["scale"] for x in chosen["options"]] if chosen else []
    other = sorted([5, 8, 11, 14, 17, 20], key=lambda z: abs(np.ptp(xyz, 0).max() * z / 100 - 0.108))
    scales = list(dict.fromkeys(a + [f"{x:03d}" for x in other]))[:2]
    samples = []
    for scale in scales:
        key = token(oid, scale)
        obj = sample_surface(
            xyz * (float(scale) / 100), faces, 1024, np.random.default_rng(int(key[:15], 16))
        )
        samples.append(
            (
                dict(
                    key=key,
                    oid=oid,
                    scale=scale,
                    dataset=o["dataset"],
                    sha=digest,
                    origin="J2-coverage",
                    n=0,
                ),
                obj,
            )
        )
    return samples


if __name__ == "__main__":
    profiles = {}
    for name in ("official", "extra"):
        for o in json.load(gzip.open(X / "profiles" / (name + ".json.gz"))):
            profiles[o["oid"]] = o
    failed = {v[0] for v in read(X / "conversion.json") if not v[2]}
    todo = [
        o
        for o in read(X / "roster.json")
        if o["v1"] is None and "test_sha" not in (o["exclude"] if o["official"] != "test" else [])
    ]
    data = np.empty((len(todo) * 2, 1024, 3), "f4")
    meta = []
    t = time.monotonic()
    with ProcessPoolExecutor(22) as pool:
        for j, task in enumerate(pool.map(entry, todo, chunksize=8), 1):
            for record, cloud in task or []:
                data[len(meta)] = cloud
                meta.append(record)
            if j % 1000 == 0:
                print(j, len(todo), round(time.monotonic() - t, 2), flush=True)
    np.save(F / "clouds.npy", data[: len(meta)])
    save(F / "bank.json", meta)
    s = dict(
        rows=len(meta), sha=sha(F / "clouds.npy"), index_sha=sha(F / "bank.json"), weights=sha(CKPT)
    )
    save(FO / "receipts/clouds.json", s)
    print(s)
