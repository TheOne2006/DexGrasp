"""Only used object scales and meshes are carried in the final delivery."""

import shutil
from concurrent.futures import ThreadPoolExecutor

from common import STAGE, WORK, read, save, sha


def copy_one(h):
    src = WORK / "meshes" / (h + ".npz")
    dst = STAGE / "assets/objects" / src.name
    if not dst.is_file() or sha(dst) != sha(src):
        tmp = dst.with_suffix(".tmp")
        shutil.copyfile(src, tmp)
        tmp.replace(dst)
    a = read(src.with_suffix(".json"))
    assert a["sha"] == h
    a["bundle_sha256"] = sha(dst)
    return a


def main():
    usage = read(WORK / "used.json")
    records = read(WORK / "bank.json")
    assets = {}
    for k, ids in zip(("train", "test"), usage):
        for i in ids:
            r = records[i]
            assert str(i) not in assets
            assets[str(i)] = {
                field: r[field] for field in ("key", "oid", "sha", "scale", "dataset", "origin")
            }
            assets[str(i)]["split"] = k
    hashes = sorted({r["sha"] for r in assets.values()})
    with ThreadPoolExecutor(14) as ex:
        geometries = list(ex.map(copy_one, hashes))
    save(STAGE / "assets/catalog.json", assets)
    save(STAGE / "assets/geometry.json", geometries)
    print("asset scale pairs", len(assets), "unique meshes", len(geometries), flush=True)


if __name__ == "__main__":
    main()
