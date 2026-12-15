"""The thinnest test rod needs a larger standard scale to settle. Add four scale options without touching the locked base."""

import os
import shutil
from pathlib import Path
import numpy as np
from common import OUT, WORK, save, sha, token, CKPT
from inventory import X, official_test
import cover_layouts as base
from scenes import scene_file
from facets import rescue
from DexGrasp.geometry.mesh import sample_surface


def prepare():
    base.initialize()
    sid = 58319
    uid = base.plan["ids"][sid - 36600]
    assert uid in official_test and not scene_file(sid).exists()
    ref = base.roster[uid]
    t = Path(os.environ["FWORK"]) / "long"
    o = Path(os.environ["FOUT"]) / "long"
    t.mkdir(exist_ok=True)
    (o / "receipts").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(o.parent / "receipts/train.csv", o / "receipts/train.csv")
    assets = base.library[0]
    s0 = len(assets)
    z = np.load(WORK / "meshes" / (ref["sha"] + ".npz"))
    rows = []
    clouds = []
    for scale in ["011", "014", "017", "020"]:
        key = token(uid, scale)
        clouds.append(
            sample_surface(
                z["v"] * (float(scale) / 100), z["f"], 1024, np.random.default_rng(int(key[:15], 16))
            )
        )
        rows.append(
            dict(
                oid=uid,
                sha=ref["sha"],
                dataset=ref["dataset"],
                scale=scale,
                key=key,
                origin="J2-long",
                n=0,
            )
        )
    assets.extend(rows)
    rec = rescue((sid, uid, None))
    if "error" in rec:
        raise ValueError(rec)
    k = rec["pose"]["i"]
    assert k >= s0
    save(t / "bank.json", rows)
    np.save(t / "clouds.npy", np.array(clouds, "f4"))
    save(
        o / "receipts/clouds.json",
        dict(
            rows=len(rows), sha=sha(t / "clouds.npy"), index_sha=sha(t / "bank.json"), weights=sha(CKPT)
        ),
    )
    save(OUT / "receipts/long-scale.json", dict(start=s0, **rec))
    save(X / "allbank.json", assets)
    (X / "facets" / f"{sid}.npz").rename(scene_file(sid))
    print("new", s0, len(assets), k)


if __name__ == "__main__":
    prepare()
