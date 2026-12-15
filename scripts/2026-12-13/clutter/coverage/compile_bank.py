"""Vectorized IK screening and read-once candidate bank for the additional rigid bodies."""

import io
import os
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from common import OUT, save, read
from inventory import X


def block(args):
    src, fp, begin, count = args
    with np.load(io.BytesIO(src.read_bytes()), allow_pickle=False) as z:
        assert z["fingerprint"].item() == fp and int(z["offset"]) == begin
        c = z["ctrl"]
        key = z["fit"]
        d = z["diag"]
        m = z["mask"]
        assert c.shape == (count, 96, 3, 29) and key.shape == (count, 96, 3, 21, 3)
        assert all(np.isfinite(v).all() for v in [c, key, d])
        assert np.array_equal(m, (d[:, :, :, 0].max(2) <= 0.003) & (d[:, :, :, 2].max(2) <= 0.003))
        return c[m], key[m], -1e3 * d[m][:, :, 0].max(1), -1 - np.nonzero(m)[1], m.sum(1)


def main():
    f = Path(os.environ["FWORK"])
    out = Path(os.environ["FOUT"])
    dest = X / "compiled"
    dest.mkdir(exist_ok=True)
    fp1 = read(out / "receipts/fm-coverage.json")["fingerprint"]
    fp2 = read(out / "long/receipts/fm-long-b.json")["fingerprint"]
    t = time.time()
    bank = read(X / "allbank.json")
    n = len(bank) - 42952
    assert n == 46108 and len(read(f / "bank.json")) == 46020
    tasks = [(f / "fm" / f"{j // 64:04d}.npz", fp1, j, min(64, 46020 - j)) for j in range(0, 46020, 64)]
    tasks.append((f / "long/fm/0000.npz", fp2, 0, 4))
    cap = (46020 + 4) * 96
    total = 0
    data = [
        np.empty((cap, *shape), typ)
        for shape, typ in [((3, 29), "f4"), ((3, 21, 3), "f4"), ((), "f4"), ((), "i4")]
    ]
    counts = np.zeros(n, "i8")
    with ThreadPoolExecutor(8) as ex:
        for j, row in enumerate(ex.map(block, tasks)):
            c, k, p, s, admitted = row
            start = j * 64 if j < len(tasks) - 1 else 46104
            counts[start : start + len(admitted)] = admitted
            for arr, x in zip(data, row[:4]):
                arr[total : total + len(c)] = x
            total += len(c)
            if j % 80 == 0:
                print(j, len(tasks), total, round(time.time() - t, 2), flush=True)
    offsets = np.r_[np.int64(0), counts.cumsum()]
    assert total == counts.sum()
    used = np.array(read(X / "primary.json"))
    extra_ids = used[used >= 42952] - 42952
    empty = (extra_ids[counts[extra_ids] == 0] + 42952).tolist()
    for nm, v in zip(("control", "k", "priority", "source", "offset"), data + [offsets]):
        tmp = dest / (nm + ".tmp.npy")
        np.save(tmp, v if nm == "offset" else v[:total])
        tmp.replace(dest / (nm + ".npy"))
    res = dict(
        fm_generated=cap,
        fm_admitted=total,
        active_pairs=len(extra_ids),
        empty=empty,
        quantiles=np.percentile(counts[extra_ids], [0, 5, 25, 50, 75, 95, 100]).tolist(),
        fingerprints=[fp1, fp2],
    )
    save(OUT / "receipts/candidates-v2.json", res)
    print(res)
    assert not empty


if __name__ == "__main__":
    main()
