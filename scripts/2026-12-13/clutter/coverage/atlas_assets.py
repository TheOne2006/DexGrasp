"""Copy every verified visual and corresponding convex representation into the new, independent release."""

import time
import csv
import sys
import os
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from common import WORK, read, save, sha
from inventory import X

V = Path(os.environ["VOL"])


def copy(digest):
    p = WORK / "meshes" / (digest + ".npz")
    q = V / "assets/objects" / p.name
    if not q.exists():
        try:
            os.link(p, q)
        except OSError:
            shutil.copyfile(p, q)
    m = read(p.with_suffix(".json"))
    assert m["sha"] == digest
    m["bundle_sha256"] = sha(q)
    return m


def assets():
    rows = read(X / "all.json")
    out = V / "assets"
    t = time.monotonic()
    meshes = sorted(set(x["sha"] for x in rows))
    s = []
    with ThreadPoolExecutor(20) as pool:
        for i, r in enumerate(pool.map(copy, meshes), 1):
            s.append(r)
            if i % 2000 == 0:
                print(i, len(s), round(time.monotonic() - t, 2), flush=True)
    save(out / "geometry.json", s)
    print(len(s), "files")


def inventory():
    rows = read(X / "all.json")
    geo = read(Path(os.environ["WEB"]) / "data/objects/geometry.json")
    out = V / "assets"
    records = []
    for o in rows:
        key = o["sha"]
        r = {
            k: o[k]
            for k in ["oid", "dataset", "category", "official", "sha", "geom", "title", "index", "role"]
        }
        for k in ["license", "author", "source", "repaired", "digest"]:
            if k in o:
                r[k] = o[k]
        r.update(
            orientation=geo[key][0], bounds_at_unit=geo[key][1], vertices=geo[key][2], faces=geo[key][3]
        )
        records.append(r)
    save(out / "inventory.json", records)
    with (out / "sources.csv").open("w", newline="", encoding="utf-8-sig") as a:
        w = csv.writer(a)
        w.writerow(
            [
                "object_id",
                "source",
                "official_split",
                "mesh_sha256",
                "object_url",
                "author_if_retrieved",
                "license_if_retrieved",
                "rebuilt_collision",
            ]
        )
        for o in records:
            url = (
                "https://sketchfab.com/3d-models/" + o["oid"]
                if o["dataset"].startswith("objaverse")
                else "https://huggingface.co/datasets/JiayiChenPKU/Dexonomy"
            )
            w.writerow(
                [
                    o["oid"],
                    o["dataset"],
                    o["official"],
                    o["sha"],
                    url,
                    o.get("author", ""),
                    o.get("license", ""),
                    int(o.get("repaired", False)),
                ]
            )
    print("inventory", len(records), len(geo), Counter(x["role"] for x in records))


if __name__ == "__main__":
    {"assets": assets, "inventory": inventory}[sys.argv[1]]()
