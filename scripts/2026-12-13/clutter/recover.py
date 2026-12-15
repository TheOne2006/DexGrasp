"""Replay scene-directed samples only on unresolved layouts and keep the primary evaluation unchanged."""

import io
import multiprocessing as mp
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache

import numpy as np
from batch import path, store_scene, summarize
from candidates import attempt, bank
from common import HAND, OUT, WORK, read, save
from playback import Replay
from scenes import read_scene


@lru_cache(6)
def segment(file):
    with np.load(io.BytesIO(file.read_bytes()), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def extra(i):
    x = segment(base / f"{i // 8:05d}.npz")
    ix = i % 8
    ids = np.flatnonzero(x["mask"][ix])
    return (x["ctrl"][ix, ids], x["fit"][ix, ids], -1e3 * x["diag"][ix, ids, :, 0].max(1), -1001 - ids)


def recover(sid):
    out = path(sid, "extra-rollouts")
    out.parent.mkdir(exist_ok=True, parents=True)
    if out.exists():
        with np.load(io.BytesIO(out.read_bytes())) as z:
            return summarize(z)
    s = read_scene(sid)
    sim = Replay(
        s, [bank()[i] for i in s["assets"]], WORK / "meshes", HAND / "right_kp.xml", WORK / "replay.so"
    )
    todo = selection[sid]
    pools = []
    rs = []
    for j, k in enumerate(s["assets"]):
        if j in todo:
            assert jobs[todo[j]]["asset"] == k
            data = extra(todo[j])
        else:
            data = [np.array([]), np.array([]), np.array([]), np.array([], dtype="i4")]
        pools.append(data)
        rs.append(attempt(sim, j, data, cap=16, early=True))
    res = store_scene(sid, s, sim, pools, rs, out)
    if "focus" in s:
        assert set(res["target"]) <= {s["targets"][0]}
    return summarize(res)


def launch(name, workers):
    global base, selection, jobs
    base = WORK / "extra" / name
    jobs = read(base / "jobs.json")
    selection = defaultdict(dict)
    for i, r in enumerate(jobs):
        selection[r["scene"]][r["target"]] = i
    bank()
    results = Counter()
    unresolved = []
    t0 = time.monotonic()
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as ex:
        pool = {ex.submit(recover, i): i for i in selection}
        for j, f in enumerate(as_completed(pool), 1):
            z = f.result()
            results.update(z)
            if not z["strong_scenes"]:
                unresolved.append(pool[f])
            if j % 25 == 0 or j == len(pool):
                print(
                    j,
                    len(pool),
                    results["strong_scenes"],
                    results["strong"],
                    results["trials"],
                    round(time.monotonic() - t0, 2),
                    flush=True,
                )
    save(base / "unresolved.json", sorted(unresolved))
    save(OUT / "receipts" / (name + "-recovery.json"), dict(**results, seconds=time.monotonic() - t0))


if __name__ == "__main__":
    launch(sys.argv[1], int(sys.argv[2]))
