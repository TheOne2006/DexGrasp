"""No project imports at runtime: exercise every container with only the release root available."""

import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from common import OUT, STAGE, WORK, read, save
from containers import NAMES
from placement import PLANES, STACKS


def generate(case):
    idx, (kind, form) = case
    out = tmp / (kind + "-" + form)
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in (
            "WORK",
            "OUT",
            "SRC",
            "STAGE",
            "PYTHONPATH",
            "WEB",
            "VIEW",
            "COVERAGE",
            "X",
            "VOL",
            "CLUTTER_TEAM",
            "V1",
            "V2",
            "EXP",
        )
    }
    x = [
        sys.executable,
        "-B",
        str(STAGE / "code/make_scene.py"),
        "--container",
        kind,
        "--structure",
        form,
        "--objects",
        "6",
        "--seed",
        str(2080 + idx),
        "--out",
        str(out),
        "--budget",
        "2" if form in ("pile", "chain", "lean") else "0",
    ]
    if form in PLANES:
        x += ["--packing", "0.7"]
    a = subprocess.run(x, cwd=tmp, env=env, capture_output=True, text=True)
    if a.returncode:
        raise RuntimeError((kind, form, a.stderr[-440:]))
    r = read(out / "scene.json")
    assert r["bin"]["family"] == kind and r["requested"] == form and r["matched"] and r["n"] == 6
    assert set(o["split"] for o in r["items"]) == {"train"}
    with np.load(out / "points.npz") as cloud:
        assert cloud["object_points"].shape == (6, 1024, 3) and cloud["scene_points"].shape == (
            6,
            2048,
            3,
        )
        assert np.all(cloud["scene_mask"].sum(1) == 512)
    y = np.load(out / "fall.npy")
    assert np.allclose(y[-1], r["settled"], atol=1.0e-6)
    if r["budget"]:
        with np.load(out / "attempts.npz") as z:
            assert set(z["target"].tolist()) == set(range(6))
            assert len(z["status"]) == r["counts"]["trials"]
            if r["counts"]["strong"]:
                with np.load(out / "positives.npz") as g:
                    assert len(g["target"]) == r["counts"]["strong"]
    return dict(
        container=kind,
        structure=form,
        seed=2080 + idx,
        passes=r.get("counts", {}).get("strong"),
        proposals=r["attempt"] + 1,
    )


if __name__ == "__main__":
    import tempfile

    forms = [
        "scatter",
        "cluster",
        "pile",
        "line",
        "single",
        "ring",
        "mixed",
        "fan",
        "wedge",
        "pile",
        "bridge",
        "grid",
        "chain",
        "pile",
        "lean",
        "pile",
        "grid",
    ]
    cases = list(zip(NAMES, forms, strict=True))
    assert set(forms) == set(PLANES + STACKS + ("pile",))
    t = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="factory-", dir=WORK / "dev-samples") as p:
        tmp = Path(p)
        with ThreadPoolExecutor(10) as ex:
            results = list(ex.map(generate, enumerate(cases)))
    save(OUT / "receipts/factory-smoke-v2.json", results)
    print("PASS", len(results), len(set(forms)), round(time.monotonic() - t, 1), flush=True)
