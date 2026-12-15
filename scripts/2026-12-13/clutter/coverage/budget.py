"""Offline comparison of fixed search budgets. Re-use only observed first-pass outcomes, never impute missing labels."""

import io
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import h5py
import numpy as np
from common import STAGE, save
from partitions import filename


def evaluate(start):
    name = filename(start)
    stat = defaultdict(Counter)
    meta = [json.loads(v) for v in (STAGE / "scenes" / (name + ".jsonl")).read_text().splitlines()]
    with h5py.File(io.BytesIO((STAGE / "rollouts" / (name + ".h5")).read_bytes()), "r") as f:
        for s in meta:
            i = s["id"]
            n = s["n"]
            r = f[f"{i:06d}"]
            assert s["split"] == "train" and s["id"] < 36000
            use = r["pass_id"][:] == 0
            j = r["target"][:][use]
            strict = r["strict"][:][use]
            quiet = r["quiet"][:][use]
            count = np.bincount(j, minlength=n)
            assert np.all(count > 0) and count.max() <= 16 and (np.diff(j) >= 0).all()
            step = np.arange(len(j)) - np.repeat(count.cumsum() - count, count)
            a, b = ptr[i : i + 2]
            supporting = (role[a:b] & 1) > 0
            order = np.lexsort(
                (np.arange(n), -np.array(s["settled"])[:, 2], -visibility[a:b], supporting)
            )
            random = np.random.default_rng([613, i]).permutation(n)
            policies = {f"all{x}": step < x for x in [4, 8, 12, 16]}
            policies["random3"] = np.isin(j, random[:3])
            policies["exposed3"] = np.isin(j, order[:3])
            policies["exposed3_plus4"] = np.isin(j, order[:3]) | (step < 4)
            sections = ["base36k", s["recipe"]]
            if i < 600:
                sections.append("calibration600")
            for k, considered in policies.items():
                pos = considered & strict
                solved = np.bincount(j[pos], minlength=n) > 0
                r0 = dict(
                    scenes=1,
                    population=n,
                    attempts=int(considered.sum()),
                    attempted_targets=len(set(j[considered])),
                    positives=int(pos.sum()),
                    quiet=int((pos & quiet).sum()),
                    solved=int(solved.sum()),
                    solved_scenes=int(pos.any()),
                    bearing_population=int(supporting.sum()),
                    solved_bearing=int((solved & supporting).sum()),
                )
                for g in sections:
                    stat[g + "/" + k].update(r0)
    return stat


def main():
    global ptr, role, visibility
    with h5py.File(STAGE / "reports/spatial.h5") as h:
        ptr = h["offset"][:]
        role = h["support_role"][:]
        visibility = h["visible_fraction"][:]
    t = time.monotonic()
    summary = defaultdict(Counter)
    with ProcessPoolExecutor(12, mp_context=mp.get_context("fork")) as pool:
        for j, v in enumerate(pool.map(evaluate, range(0, 36000, 50)), 1):
            for key, ct in v.items():
                summary[key].update(ct)
            if j % 100 == 0:
                print(j, round(time.monotonic() - t, 1), flush=True)
    core = summary["base36k/all16"]
    assert core["population"] == 225530 and core["attempted_targets"] == 225530
    for k, g in summary.items():
        if k == "calibration600/all16":
            assert (
                g["population"] == 3600
                and g["attempts"] == 23620
                and g["solved"] == 2294
                and g["positives"] == 14764
            )
    save(STAGE / "reports/budget.json", summary)
    for k, v in sorted(summary.items()):
        if k.startswith("base36k/"):
            print(k, v)


if __name__ == "__main__":
    main()
