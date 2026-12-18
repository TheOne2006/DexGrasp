"""Compare the single-scene CLI with batched production on identical seeds and the same hand budget."""

import json
import sys
import tempfile
import subprocess
import os
import time
from pathlib import Path
import numpy as np
from common import OUT, WORK, STAGE, read, save


def launch(path, seed, count, workers):
    cmd = [
        sys.executable,
        "-B",
        str(STAGE / "code/make_scene.py"),
        "--out",
        str(path),
        "--structure",
        "scatter",
        "--container",
        "tray",
        "--packing",
        "0.21",
        "--target",
        "sem_Teapot_5a471458da447600fea9cf313bd7758b",
        "--background",
        "sem_SkateBoard_d31aaca67fd8ef1827d17dabad15093",
        "--objects",
        "4",
        "--seed",
        str(seed),
        "--budget",
        "3",
        "--count",
        str(count),
        "--workers",
        str(workers),
    ]
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        in (
            "HOME",
            "PATH",
            "LANG",
            "LC_ALL",
            "TMPDIR",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OMP_NUM_THREADS",
            "PYTHONPATH",
            "PYTHONSAFEPATH",
            "PYTHONNOUSERSITE",
            "PYTHONDONTWRITEBYTECODE",
            "LD_LIBRARY_PATH",
        ) or k.startswith("DEXGRASP_")
    }
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(STAGE / "code"), env.get("PYTHONPATH"))))
    start = time.perf_counter()
    result = subprocess.run(cmd, cwd=path.parent, capture_output=True, text=True, env=env)
    if result.returncode:
        raise ValueError(result.stderr[-1000:])
    return time.perf_counter() - start, json.loads(result.stdout.splitlines()[-1])


def same(a, b):
    assert read(a / "scene.json") == read(b / "scene.json")
    assert np.array_equal(np.load(a / "fall.npy"), np.load(b / "fall.npy"))
    assert {v.name for v in a.iterdir()} == {v.name for v in b.iterdir()}
    names = []
    for f in a.glob("*.npz"):
        with np.load(f) as x, np.load(b / f.name) as y:
            assert set(x) == set(y)
            for k in x:
                assert np.array_equal(x[k], y[k]), (a, b, k)
                names.append(k)
    return len(names)


def test(root):
    start = 420
    count = 8
    results = {}
    dur = []
    n = 0
    positive = 0
    fields = 0
    for i in range(count):
        dt, r = launch(root / str(i), start + i, 1, 1)
        n += r["counts"]["trials"]
        positive += r["counts"]["strong"]
        dur.append(dt)
        for f in (root / str(i)).glob("*.npz"):
            with np.load(f) as values:
                fields += len(values.files)
        print("individual", i, round(dt, 2), flush=True)
    results.update(
        seeds=list(range(start, start + count)),
        count=count,
        individual_s=round(sum(dur), 3),
        trials=n,
        individual_fields=fields,
        strict=positive,
        budget=3,
    )
    for w in (1, 4):
        path = root / f"batch{w}"
        dt, r = launch(path, start, count, w)
        assert r["counts"]["trials"] == n and r["counts"]["strong"] == positive
        same_fields = sum(same(root / str(i), path / f"{start + i:06d}") for i in range(count))
        results["batch_workers_" + str(w)] = dict(
            wall_s=round(dt, 3), equal_fields=same_fields, elapsed_ratio=round(sum(dur) / dt, 3)
        )
        print("batch", w, dt, flush=True)
    save(OUT / "receipts/portable-batch.json", results)
    print(results)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="portable-batch-", dir=WORK / "dev-samples") as d:
        test(Path(d))
