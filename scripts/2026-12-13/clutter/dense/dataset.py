"""Compact, relocatable data_v2 storage with one observation record per scene slot."""

import os, json, io, shutil, time
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import h5py, numpy as np
from common import read, save, sha
from engine import W, V, J
from partitions import filename, blocks

NEW, REL = [Path(os.environ[k]) for k in ("NEW", "REL")]


def link(src, dst):
    dst.parent.mkdir(exist_ok=True, parents=True)
    if dst.exists():
        if os.path.samefile(src, dst):
            return
        raise FileExistsError(dst)
    os.link(src, dst)


def read_block(sid):
    tag = filename(sid)
    return [json.loads(line) for line in (V / "scenes" / (tag + ".jsonl")).read_text().splitlines()]


def write_column(h, k, v):
    params = {}
    if v.nbytes > 8192:
        chunk = min(len(v), max(16, min(512, 128 * 1024 // max(1, v[0].nbytes))))
        params = dict(shuffle=True, compression="lzf", chunks=(chunk,) + v.shape[1:])
    h.create_dataset(k, data=v, **params)


def base_part(i):
    tag = filename(i)
    old = V / "shards" / (tag + ".h5")
    dst = NEW / "shards" / old.name
    assert sha(old) == digests["shards/" + old.name]
    train = tag.startswith("train-")
    meta = read_block(i)
    permitted = [s for s in meta if not train or s["id"] in keep]
    assert permitted
    original = [s["id"] for s in permitted]
    if len(permitted) == 50:
        link(old, dst)
    else:
        with h5py.File(io.BytesIO(old.read_bytes())) as src:
            obs = src["observations"]
            q = src["grasps"]
            mask = np.isin(
                obs["scene_id"][:], np.asarray([f"C{k:06d}" for k in original], dtype="S7")
            )
            indices = q["observation_index"][:]
            chosen = mask[indices]
            tmp = dst.with_suffix(".h5.part")
            with h5py.File(tmp, "w", libver="latest", driver="core", backing_store=True) as h:
                h.attrs.update(dict(src.attrs))
                left = h.create_group("observations")
                right = h.create_group("grasps")
                for key, d in obs.items():
                    write_column(left, key, d[:][mask])
                for key, d in q.items():
                    value = d[:][chosen]
                    if key == "observation_index":
                        value = np.cumsum(mask, dtype=np.int64)[value] - 1
                    write_column(right, key, value)
            tmp.replace(dst)
    with h5py.File(dst) as f:
        obs = f["observations"]
        refs = f["grasps/observation_index"][:]
        slot = obs["instance"][:]
        sc = obs["scene_id"][:]
        assert {int(x[1:]) for x in sc} == set(original)
        assert len(refs) > 0 and int(refs.min()) >= 0 and int(refs.max()) < len(slot)
        if train:
            ids = set(obs["object_id"].asstr()[:])
            assert ids <= allowed
    count = 0
    assets = set()
    with (NEW / "scenes" / (tag + ".jsonl")).open("w") as out:
        for r in permitted:
            assert r["observation_begin"] >= count
            r["observation_begin"] = count
            assert np.array_equal(slot[count : count + r["n"]], np.arange(r["n"]))
            assert (sc[count : count + r["n"]] == f"C{r['id']:06d}".encode()).all()
            if train:
                assert r["id"] not in smoke and r.get("source_scene") not in smoke
            r["v2_tally"] = r.pop("tally")
            assets.update(r["assets"])
            out.write(json.dumps(r, separators=(",", ":"), ensure_ascii=False) + "\n")
            count += r["n"]
    assert count == len(sc)
    return tag, len(refs), len(original), count, assets, dst.stat().st_size, len(permitted) == 50


def prepare():
    global keep, smoke, allowed, digests
    assert (
        not REL.exists() and NEW.name == ".clutter-5m.build" and not (NEW / "SHA256SUMS").exists()
    )
    keep = set(read(W / "train_ids.json"))
    smoke = set(read(W / "experimental.json")["smoke"])
    assert not keep & smoke
    allowed = {x["oid"] for x in read(W / "bank.json")}
    digests = {r[66:]: r[:64] for r in (V / "SHA256SUMS").read_text().splitlines()}
    for folder in ("shards", "scenes", "assets", "splits", "reports", "code"):
        (NEW / folder).mkdir(exist_ok=True, parents=True)
    for folder in ("hand", "assets/sharpa"):
        for path in (V / folder).rglob("*"):
            if path.is_file():
                link(path, NEW / path.relative_to(V))
    ids = sorted(set(i // 50 * 50 for i in keep) | set(blocks("test")))
    table = {}
    assets = set()
    ct = Counter()
    tick = time.time()
    with ProcessPoolExecutor(14, mp_context=mp.get_context("fork")) as ex:
        for j, (tag, rows, layouts, objects, keys, size, same) in enumerate(
            ex.map(base_part, ids), 1
        ):
            assets.update(keys)
            table[tag] = rows
            split = tag.split("-")[0]
            ct.update(
                {
                    split + "_scenes": layouts,
                    split + "_instances": objects,
                    split + "_labels": rows,
                    "shared_bytes": size if same else 0,
                    "rewritten_blocks": int(not same),
                }
            )
            if j % 200 == 0:
                print(j, len(ids), round(time.time() - tick, 1), flush=True)
    plan = read(W / "plan.json")
    assert (
        ct["train_labels"] == plan["base"]["positive"]
        and ct["train_instances"] == plan["base"]["targets"]
        and ct["train_scenes"] == len(keep)
    )
    assert ct["test_labels"] == read(V / "manifest.json")["test"]["positive"]
    save(W / "base-parts.json", table)
    cat = {k: v for k, v in read(V / "assets/catalog.json").items() if int(k) in assets}
    hashes = {r["sha"] for r in cat.values()}
    save(NEW / "assets/catalog.json", cat)
    used_ids = {v["oid"] for v in cat.values()}
    save(
        NEW / "assets/inventory.json",
        [r for r in read(V / "assets/inventory.json") if r["oid"] in used_ids],
    )
    link(V / "reports/official-objects.json", NEW / "reports/official-objects.json")
    from concurrent.futures import ThreadPoolExecutor

    def attach(g):
        name = "assets/objects/" + g + ".npz"
        if sha(V / name) != digests[name]:
            raise ValueError(name)
        link(V / name, NEW / name)

    with ThreadPoolExecutor(16) as ex:
        list(ex.map(attach, hashes))
    ct["shared_meshes"] = len(hashes)
    save(J / "receipts/inputs-ready.json", ct)
    print("ready", ct, flush=True)


if __name__ == "__main__":
    prepare()
