"""Collect discarded near-boundary grasps without mixing diagnostic trials into production."""

import os, time, json, io
import numpy as np, h5py
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from common import read, save, arrays, sha
from partitions import filename

W, V, J = [Path(os.environ[n]) for n in ("W", "V2", "JOB")]


def table(name):
    with h5py.File(V / "assets" / (name + ".h5"), "r") as f:
        keys = f["key"][:]
        ptr = f["offset"][:]
        ctrl = f["ctrl"][:]
        src = f["source"][:]
    return {
        (int(k) if keys.ndim == 1 else tuple(map(int, k))): (ctrl[a:b], src[a:b])
        for k, a, b in zip(keys, ptr[:-1], ptr[1:])
    }


def extract(i):
    tag = filename(i)
    rows = [json.loads(z) for z in (V / "scenes" / (tag + ".jsonl")).read_text().splitlines()]
    out = W / "border" / f"{i // 50:04d}.npz"
    if out.exists():
        return read(out.with_suffix(".json"))
    picks = []
    sources = []
    prev = []
    p = [0]
    p0 = [0]
    pri = []
    used = []
    positive = []
    stat = Counter()
    with h5py.File(io.BytesIO((V / "rollouts" / (tag + ".h5")).read_bytes()), "r") as f:
        for r in rows:
            sid = r["id"]
            if sid not in keep:
                continue
            assert r["split"] == "train" and set(r["assets"]) <= keyset
            g = f[f"{sid:06d}"]
            t = g["target"][:]
            s = g["screen"][:]
            a = g["strict"][:]
            assert set(t) == set(range(r["n"]))
            own = g["screen_target"][:]
            src = g["bank_source"][:]
            old = g["ctrl"][:]
            valid = (s[:, 3] == 9) & (s[:, 0] <= 0.002) & (s[:, 1] <= 0.005) & (s[:, 2] <= 0.003)
            assert valid.sum() == g["survived"][:].sum()
            ratio = (s[:, :3] / [0.002, 0.005, 0.003]).max(axis=1)
            # Test all marginal cases. Previously attempted or audit-only representatives remain excluded.
            valid = (~valid) & (s[:, 3] >= 0) & (ratio <= 1.5)
            valid[g["screen_row"][:]] = False
            if sid in hold:
                valid[hold[sid]] = False
            for j, k in enumerate(r["assets"]):
                parts = [banks[0][k]] + [v[sid, j] for v in banks[1:] if (sid, j) in v]
                local = own == j
                ref = src[local]
                assert np.array_equal(ref, np.concatenate([x[1] for x in parts]))
                selected = valid[local]
                ctrl = np.concatenate([x[0] for x in parts])[selected]
                seq = np.flatnonzero(t == j)
                picks.append(ctrl)
                sources.append(ref[selected])
                p.append(p[-1] + len(ctrl))
                prev.append(old[seq, 1].astype("f4"))
                p0.append(p0[-1] + len(seq))
                positive.append(a[seq])
                used.append((sid, j, k))
                stat.update(
                    instances=1, spare=len(ctrl), base=int(a[seq].sum()), attempted=len(seq)
                )
    arrays(
        out,
        slot=np.array(used, "i4"),
        start=np.array(p, "i4"),
        ctrl=np.concatenate(picks),
        source=np.concatenate(sources),
        ptr=np.array(p0, "i4"),
    )
    save(out.with_suffix(".json"), stat)
    return stat


if __name__ == "__main__":
    import csv
    from collections import defaultdict

    hold = defaultdict(list)
    with (J / "reports/countercheck.csv").open() as h:
        for row in csv.DictReader(h):
            hold[int(row["scene"])].append(int(row["screen_row"]))
    assert sum(map(len, hold.values())) == 4606
    (W / "border").mkdir(exist_ok=True)
    start = time.monotonic()
    keep = set(read(W / "train_ids.json"))
    keyset = {r["asset"] for r in read(W / "bank.json")}
    blocks = sorted({(i // 50) * 50 for i in keep})
    banks = [table(x) for x in ["proposals", "directed", "refinements"]]
    print("banks", list(map(len, banks)), flush=True)
    stat = Counter()
    with ProcessPoolExecutor(22, mp_context=get_context("fork")) as pool:
        for n, v in enumerate(pool.map(extract, blocks), 1):
            stat.update(v)
            if n % 100 == 0:
                print(n, len(blocks), stat, round(time.monotonic() - start, 1), flush=True)
    plan = read(W / "plan.json")
    assert stat["instances"] == plan["base"]["targets"] and stat["base"] == plan["base"]["positive"]
    save(W / "border.json", stat)
    print("ready", stat, len(blocks), flush=True)
