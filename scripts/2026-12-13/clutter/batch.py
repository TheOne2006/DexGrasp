"""Run complete scene-target validation. Each output is an atomic, self-describing replay cache."""

import argparse
import io
import multiprocessing as mp
import os
from pathlib import Path
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache

import numpy as np
from candidates import attempt, bank
from common import HAND, OUT, WORK, arrays, save
from playback import STRESS, Replay, mode, require_control
from partitions import targets
from scenes import read_scene


@lru_cache(1)
def controls():
    # Read once per process group then share the arrays via copy-on-write.
    data = tuple(
        np.load(WORK / "compiled" / (key + ".npy"), allow_pickle=False)
        for key in ("control", "k", "priority", "source", "offset")
    )
    for a in data:
        a.flags.writeable = False
    assert data[-1][-1] == len(data[0]) == len(data[1]) == len(data[2]) == len(data[3])
    if os.environ.get("COVERAGE") == "1":
        x = Path(os.environ["X"])
        second = tuple(
            np.load(x / "compiled" / (key + ".npy"), allow_pickle=False)
            for key in ("control", "k", "priority", "source", "offset")
        )
        assert len(second[-1]) + len(data[-1]) - 2 <= len(bank())
        new_offsets = np.r_[data[-1], second[-1][1:] + data[-1][-1]]
        # Context-only identities have an empty interval. They never become candidate targets.
        offsets = np.pad(new_offsets, (0, len(bank()) + 1 - len(new_offsets)), mode="edge")
        data = (*(np.concatenate((a, b)) for a, b in zip(data[:-1], second[:-1])), offsets)
        for a in data:
            a.flags.writeable = False
        assert offsets[-1] == len(data[0]) == len(data[1]) == len(data[2]) == len(data[3])
    assert len(data[-1]) == len(bank()) + 1
    return data


def by_id(i):
    *data, offset = controls()
    return tuple(a[offset[i] : offset[i + 1]] for a in data)


def path(sid, sub="attempts"):
    return WORK / sub / f"{sid // 1000:03d}" / f"{sid:06d}.npz"


def store_scene(sid, scene, sim, pools, results, out):
    rows = []
    traces = []
    ix = [0]
    status = []
    source = []
    beg = [0]
    for j, (data, r) in enumerate(zip(pools, results)):
        ctrl, k, priority, src = data
        status.append(r["screen"])
        source.append(src)
        beg.append(beg[-1] + len(src))
        for c, t in zip(r["chosen"], r["tries"]):
            rows.append(
                (
                    j,
                    c,
                    src[c],
                    priority[c],
                    t["code"],
                    t["metrics"],
                    t["axes"],
                    t["timing"],
                    t["entry"],
                    t["lift"],
                    t["control"],
                )
            )
            traces.append(t["trace"])
            ix.append(ix[-1] + len(traces[-1]))

    def col(n, dtype, shape=()):
        return np.array([r[n] for r in rows], dtype=dtype).reshape((len(rows), *shape))

    report = dict(
        grasp_control=mode(),
        native_sha256=sim.lib.fingerprint,
        id=sid,
        asset=np.array(scene["assets"], dtype="i4"),
        n=scene["n"],
        offered=np.array([x["n"] for x in results], "i4"),
        survived=np.array([x["surviving"] for x in results], "i4"),
        target=col(0, "i2"),
        chosen=col(1, "i4"),
        source=col(2, "i4"),
        priority=col(3, "f4"),
        status=col(4, "u1"),
        metrics=col(5, "f4", (13,)),
        axes=col(6, "i2", (6,)),
        phase=col(7, "i2", (5,)),
        entry=col(8, "f8"),
        lift=col(9, "f8"),
        ctrl=col(10, "f8", (3, 29)),
        ptr=np.array(ix, "i8"),
        states=np.concatenate(traces) if traces else np.empty((0, sim.m.nq), "f4"),
        bank_offset=np.array(beg, "i4"),
        bank_source=np.concatenate(source).astype("i4"),
        screen=np.nan_to_num(np.concatenate(status), nan=-1.0).astype("f4"),
    )
    arrays(out, **report)
    return report


def summarize(z):
    require_control(z)
    valid = z["status"] == 0
    strong = valid & np.all(z["axes"] == STRESS, axis=1)
    clean = strong & (z["metrics"][:, 6] <= 0.02) & (z["metrics"][:, 7] <= 15)
    return dict(
        scenes=1,
        instances=int(z["n"]),
        targets=int(np.count_nonzero(z["offered"])),
        screened=int(z["offered"].sum()),
        feasible=int(z["survived"].sum()),
        attempted_targets=len(set(z["target"])),
        trials=len(valid),
        lifted=int(valid.sum()),
        strong=int(strong.sum()),
        clean=int(clean.sum()),
        fm=int((z["source"] < 0).sum()),
        strong_fm=int((strong & (z["source"] < 0)).sum()),
        strong_targets=len(set(z["target"][strong])),
        strong_scenes=int(strong.any()),
    )


def run(sid):
    out = path(sid)
    if out.is_file():
        with np.load(io.BytesIO(out.read_bytes()), allow_pickle=False) as z:
            return summarize(z)
    scene = read_scene(sid)
    items = [bank()[k] for k in scene["assets"]]
    selected = set(targets(scene))
    empty = (np.array([]), np.array([]), np.array([]), np.array([], dtype="i4"))
    pools = [by_id(i) if j in selected else empty for j, i in enumerate(scene["assets"])]
    if "targets" in scene:
        assert items[scene["targets"][0]]["oid"] == scene["focus"]
        assert scene["targets"][0] in selected
    assert all(len(pools[j][0]) for j in selected), (sid, "no proposals")
    sim = Replay(scene, items, WORK / "meshes", HAND / "right_kp.xml", WORK / "replay.so")
    results = [attempt(sim, j, d, 16, sid >= 600) for j, d in enumerate(pools)]
    if {j for j, r in enumerate(results) if r["tries"]} != selected:
        raise RuntimeError((sid, "missing trial"))
    return summarize(store_scene(sid, scene, sim, pools, results, out))


def dispatch(start, end, workers, name, func=run, ids=None, *, need_primary=True):
    for i in range(start // 1000, (end - 1) // 1000 + 1):
        (WORK / "attempts" / f"{i:03d}").mkdir(parents=True, exist_ok=True)
    receipt = OUT / "receipts" / (name + ".json")
    begin = time.monotonic()
    count = Counter()
    errors = {}
    sequence = list(range(start, end)) if ids is None else ids
    print("loading", start, end, workers, flush=True)
    bank()
    if need_primary:
        controls()
    print("ready", time.monotonic() - begin, flush=True)
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as ex:
        jobs = {ex.submit(func, i): i for i in sequence}
        for j, f in enumerate(as_completed(jobs), 1):
            try:
                count.update(f.result())
            except Exception as exc:
                errors[str(jobs[f])] = repr(exc)[:150]
                if len(errors) <= 4:
                    traceback.print_exc()
                if len(errors) >= max(20, len(sequence) // 50):
                    for pending in jobs:
                        pending.cancel()
                    raise
            if j % 100 == 0 or j == len(sequence) or j == 10:
                elapsed = round(time.monotonic() - begin, 2)
                print(
                    j,
                    "/",
                    len(sequence),
                    "ok",
                    count["scenes"],
                    "trials",
                    count["trials"],
                    "strong",
                    count["strong"],
                    "strong scenes",
                    count["strong_scenes"],
                    "sec",
                    elapsed,
                    "exceptions",
                    len(errors),
                    flush=True,
                )
                save(
                    receipt,
                    dict(
                        start=start, end=end, completed=j, totals=count, errors=errors, wall_s=elapsed
                    ),
                )
    if errors:
        raise RuntimeError(f"{len(errors)} jobs to retry")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("start", type=int)
    a.add_argument("end", type=int)
    a.add_argument("workers", type=int)
    a.add_argument("name")
    args = a.parse_args()
    dispatch(args.start, args.end, args.workers, args.name)
