"""Materialize an ephemeral, slot-indexed FM minibatch cache on the Dev node. All source indices are audited."""

from pathlib import Path
import time, os, io, json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from common import read, save, sha, CKPT
import numpy as np
import h5py
from partitions import blocks, filename

D, W, V, O, T = map(lambda k: Path(os.environ[k]), ["NEW", "W", "V2", "AUX", "RT"])
cache = T / "data"


def chunk(tag):
    name = "shards/" + tag + ".h5"
    raw = (D / name).read_bytes()
    with h5py.File(io.BytesIO(raw), "r") as h:
        import hashlib

        g = h["grasps"]
        o = h["observations"]
        ids = o["object_id"].asstr()[:]
        scenes = o["scene_id"].asstr()[:]
        oid = np.array([int(x[1:]) for x in scenes])
        assert set(ids) <= eligible and set(oid) <= allowed and not set(ids) & protected
        ref = g["observation_index"][:]
        used, back = np.unique(ref, return_inverse=True)
        assert ref.min() >= 0 and ref.max() < len(ids) and len(ref) == totals[tag]
        mask = o["scene_mask"][:][used]
        pts = o["object_points"][:][used]
        ctx = o["scene_points"][:][used]
        assert (mask == 0).sum(1).min() == 1536 and np.all(mask.sum(1) == 512)
        env = ctx[mask == 0].reshape(len(mask), 1536, 3)[:, :1024]
        center = pts.mean(axis=1, dtype=np.float64).astype("f4")
        cp = np.stack([pts, env], 1)
        cp = (cp - center[:, None, None, :]) / 0.2
        kp = (g["keypoints_gt"][:] - center[back, None, None, :]) / 0.2
        assert np.isfinite(kp).all() and np.isfinite(cp).all()
        return tag, cp, kp, back, hashlib.sha256(raw).hexdigest(), int(g["quiet"][:].sum())


def main():
    global eligible, allowed, protected, totals
    eligible = {r["oid"] for r in read(W / "bank.json")}
    allowed = set(read(W / "train_ids.json"))
    forbidden = read(V / "reports/official-objects.json")["records"]
    protected = {v["oid"] for v in forbidden}
    assert not eligible & protected
    geom = {v["geom"] for v in forbidden}
    hashes = {v["sha"] for v in forbidden}
    for v in read(V / "assets/inventory.json"):
        if v["oid"] in eligible:
            assert v["sha"] not in hashes and v["geom"] not in geom and v["role"] == "train"
    assert not allowed & set(read(W / "experimental.json")["smoke"])
    totals = read(W / "base-parts.json")
    tasks = sorted(k for k in totals if k.startswith("train-"))
    p = read(W / "base-unique.json")
    n = p["unique"]
    assert n == p["eligible"] == 757271
    points = read(O.parent / "reports/cloud-and-screen.json")["total"]["solved"]
    cache.mkdir(exist_ok=True)

    def create(k, shape, dtype="f4"):
        return np.lib.format.open_memmap(cache / (k + ".npy"), mode="w+", dtype=dtype, shape=shape)

    cloud = create("cloud", (points, 2, 1024, 3))
    keypoints = create("target", (n, 3, 21, 3))
    refs = create("obs", (n,), "i4")
    a = b = quiet = 0
    t0 = time.time()
    proof = {}
    with ProcessPoolExecutor(7, mp_context=get_context("fork")) as ex:
        for i, (k, cp, gt, back, sig, nq) in enumerate(ex.map(chunk, tasks), 1):
            proof[k] = sig
            cloud[a : a + len(cp)] = cp
            keypoints[b : b + len(gt)] = gt
            refs[b : b + len(gt)] = back + a
            a += len(cp)
            b += len(gt)
            quiet += nq
            if i % 100 == 0:
                print(i, a, b, round(time.time() - t0, 1), flush=True)
    assert a == points and b == n
    for arr in (cloud, keypoints, refs):
        arr.flush()
    result = dict(
        model="Clutter J2",
        count=n,
        observations=a,
        layouts=len(allowed),
        quiet=quiet,
        training_ids=len(eligible),
        official_overlap=0,
        smoke_overlap=0,
        hashes=proof,
        cache={k: sha(cache / (k + ".npy")) for k in ["cloud", "target", "obs"]},
        hand=sha(V / "hand/hand_spec.json"),
    )
    save(O / "training-index.json", result)
    print("ready", n, a, quiet)


if __name__ == "__main__":
    main()
