"""Combine input banks with stable array offsets. Context point sets supply occlusion, never hand targets."""

import os
import shutil
from pathlib import Path
import numpy as np
from common import WORK, OUT, read, sha, save
from inventory import X
from DexGrasp.geometry.mesh import sample_surface


def main():
    f = Path(os.environ["FWORK"])
    out = Path(os.environ["FOUT"]) / "combined"
    path = X / "combined"
    path.mkdir(exist_ok=True)
    (out / "receipts").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(OUT / "receipts/train.csv", out / "receipts/train.csv")
    bank = read(X / "allbank.json")
    data = np.empty((len(bank), 1024, 3), "f4")
    for start, root in [(0, WORK), (42952, f), (89056, f / "long")]:
        meta = read(root / "bank.json")
        assert bank[start : start + len(meta)] == meta
        data[start : start + len(meta)] = np.load(root / "clouds.npy", mmap_mode="r")
    for j in range(88972, 89056):
        r = bank[j]
        assert r["origin"] == "context-only"
        with np.load(WORK / "meshes" / (r["sha"] + ".npz")) as z:
            data[j] = sample_surface(
                z["v"] * (int(r["scale"]) / 100), z["f"], 1024, np.random.default_rng(j)
            )
    assert np.isfinite(data).all() and (np.ptp(data, axis=1).max(axis=1) > 0.004).all()
    assert len(data) == 89060
    np.save(path / "clouds.npy", data)
    save(path / "bank.json", bank)
    if not (path / "extra").exists():
        (path / "extra").symlink_to(WORK / "extra", target_is_directory=True)
    record = dict(
        rows=len(data),
        sha=sha(path / "clouds.npy"),
        index_sha=sha(path / "bank.json"),
        weights=read(OUT / "receipts/clouds.json")["weights"],
    )
    save(out / "receipts/clouds.json", record)
    print(record)


if __name__ == "__main__":
    main()
