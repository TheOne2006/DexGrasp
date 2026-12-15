"""A single occurrence means one scene, slot and complete three-frame label."""

import io, os, time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np, h5py
from common import read, save
from engine import W, V, J
from partitions import filename


def distinct(data):
    ref = data["observation_index"]
    keys = np.concatenate(
        [ref[:, None].astype("f4")]
        + [data[k].reshape(len(ref), -1).astype("f4") for k in ["R", "t", "q"]],
        axis=1,
    )
    keys[keys == 0] = 0
    records = np.ascontiguousarray(keys).view(("V", keys.shape[1] * 4)).reshape(-1)
    return np.sort(np.unique(records, return_index=True)[1])


def group(start):
    name = filename(start)
    with h5py.File(io.BytesIO((V / "shards" / (name + ".h5")).read_bytes()), "r") as h:
        g = h["grasps"]
        o = h["observations"]
        allowed = np.array([int(k[1:]) in good for k in o["scene_id"][:]])
        ind = np.flatnonzero(allowed[g["observation_index"][:]])
        valid = distinct({k: g[k][:][ind] for k in ["R", "q", "t", "observation_index"]})
        return name, len(ind), len(valid), int(allowed.sum())


if __name__ == "__main__":
    good = set(read(W / "train_ids.json"))
    t = time.monotonic()
    with ProcessPoolExecutor(10, mp_context=get_context("fork")) as ex:
        results = list(ex.map(group, sorted({s // 50 * 50 for s in good}), chunksize=5))
    n = sum(r[1] for r in results)
    dedup = sum(r[2] for r in results)
    obs = sum(r[3] for r in results)
    assert (
        n == read(W / "plan.json")["base"]["positive"]
        and obs == read(W / "plan.json")["base"]["targets"]
    )
    plan = dict(
        eligible=n,
        unique=dedup,
        identical=n - dedup,
        instances=obs,
        blocks=len(results),
        elapsed=time.monotonic() - t,
    )
    print(plan)
    save(W / "base-unique.json", plan)
