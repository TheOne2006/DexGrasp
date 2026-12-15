"""Compact checked model results and source controls once. Workers share the read-only mmap."""

import time
from pathlib import Path

import numpy as np
from common import OUT, WORK, read, save


def main():
    start = time.monotonic()
    base = WORK / "compiled"
    base.mkdir(exist_ok=True)
    records = read(WORK / "bank.json")
    fp = read(OUT / "receipts/fm-prod-a.json")["fingerprint"]
    target = len(records)
    total = 0
    cap = target * 96 + sum(min(32, r["n"]) for r in records)
    # Indices >=0 refer to exact Tabletop rows in the original shard; -1-j is FM sample j.
    control = np.empty((cap, 3, 29), dtype="f4")
    k = np.empty((cap, 3, 21, 3), dtype="f4")
    row = np.empty((cap,), dtype="i4")
    score = np.empty((cap,), dtype="f4")
    offsets = [0]
    tt_rows = 0
    fm_count = 0
    mask_count = 0
    empty = []

    def load(p):
        import io

        with np.load(io.BytesIO(p.read_bytes()), allow_pickle=False) as pack:
            return {z: pack[z] for z in pack.files}

    last = None
    for i, r in enumerate(records):
        if last != r["origin"]:
            last = r["origin"]
            t = load(WORK / "bank" / Path(last).with_suffix(".npz"))
        if i % 64 == 0:
            f = load(WORK / "fm" / f"{i // 64:04d}.npz")
            assert f["fingerprint"].item() == fp and int(f["offset"]) == i
            assert f["ctrl"].shape == (min(64, target - i), 96, 3, 29)
            d = f["diag"]
            assert np.isfinite(f["ctrl"]).all() and np.isfinite(f["fit"]).all() and np.isfinite(d).all()
            assert np.array_equal(
                f["mask"], (d[:, :, :, 0].max(2) <= 0.003) & (d[:, :, :, 2].max(2) <= 0.003)
            )
            fm_count += f["mask"].size
            mask_count += int(f["mask"].sum())
        a = r["begin"]
        n = min(32, r["n"])
        sl = slice(total, total + n)
        o = slice(a, a + n)
        control[sl] = t["ctrl"][o]
        k[sl] = t["k"][o]
        row[sl] = t["row"][o]
        score[sl] = np.nan_to_num(t["s"][o], nan=0)
        total += n
        tt_rows += n
        b = i % 64
        inds = np.flatnonzero(f["mask"][b])
        sl = slice(total, total + len(inds))
        control[sl] = f["ctrl"][b, inds]
        k[sl] = f["fit"][b, inds]
        row[sl] = -1 - inds
        score[sl] = -f["diag"][b, inds, :, 0].max(1) * 1000
        total += len(inds)
        if offsets[-1] == total:
            empty.append(i)
        offsets.append(total)
        if i % 2048 == 0:
            print(i, total, "elapsed", round(time.monotonic() - start, 1), flush=True)
    for name, a in [("control", control), ("k", k), ("source", row), ("priority", score)]:
        temp = base / (name + ".tmp.npy")
        np.save(temp, a[:total])
        temp.replace(base / (name + ".npy"))
    assert fm_count == target * 96 and total == tt_rows + mask_count
    result = dict(
        pairs=target,
        total=total,
        fm_generated=fm_count,
        fm_admitted=mask_count,
        tabletop=tt_rows,
        empty=empty,
        quantiles=np.percentile(np.diff(offsets), [0, 5, 25, 50, 75, 95, 100]).tolist(),
        fingerprint=fp,
    )
    print(str(result)[:420])
    np.save(base / "offset.npy", np.array(offsets, dtype="i8"))
    save(OUT / "receipts/candidates.json", result)


if __name__ == "__main__":
    main()
