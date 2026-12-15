"""Derive optional background-only placement poses. Main training pools never import these controls."""

import gzip
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from partitions import blocks, filename
from common import STAGE, read
from layout_index import patch
from world import rotation, mesh


def profiles(ij):
    k, qs = ij
    item = catalog[k]
    cv = (
        mesh(STAGE / "assets/objects" / (item["sha"] + ".npz"))["cv"].astype(float)
        * float(item["scale"])
        / 100.0
    )
    result = []
    for j, q in enumerate(qs):
        v = rotation(q).apply(cv)
        lo = v.min(0)
        hi = v.max(0)
        d = hi - lo
        top = patch(v[v[:, 2] > hi[2] - 0.002], d)
        base = patch(v[v[:, 2] < lo[2] + 0.002], d)
        result.append(
            dict(
                i=k, j=200 + j, d=d.tolist(), mid=((lo + hi) / 2).tolist(), rot=q, top=top, bottom=base
            )
        )
    return result


def build():
    global catalog
    catalog = {
        int(k): r for k, r in read(STAGE / "assets/catalog.json").items() if r["role"] != "train"
    }
    roster = {o["oid"]: o for o in read(STAGE / "assets/inventory.json")}
    orientations = defaultdict(list)
    for split in ["internal", "test"]:
        for a in blocks(split):
            for ln in (STAGE / "scenes" / (filename(a) + ".jsonl")).read_text().splitlines():
                s = json.loads(ln)
                for j, k in enumerate(s["assets"]):
                    if k in catalog and s["physics"]["min_z"][j] < 0.001 and len(orientations[k]) < 2:
                        orientations[k].append(s["settled"][j][3:])
    for k, v in catalog.items():
        orientations[k].append(roster[v["oid"]]["orientation"])
    by_name = defaultdict(list)
    with ProcessPoolExecutor(12) as ex:
        for k, poses in zip(
            sorted(catalog), ex.map(profiles, sorted(orientations.items()), chunksize=4), strict=True
        ):
            by_name[catalog[k]["oid"]].extend(poses)
    assert len(by_name) == 3387
    temp = STAGE / "assets/context-poses.tmp"
    with gzip.open(temp, "wt", compresslevel=4) as f:
        json.dump(by_name, f, separators=(",", ":"), allow_nan=False)
    temp.replace(STAGE / "assets/context-poses.json.gz")
    print("optional background identities", len(by_name), "non-training scales", len(catalog))


if __name__ == "__main__":
    build()
