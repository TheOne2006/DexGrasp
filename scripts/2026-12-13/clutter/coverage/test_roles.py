"""Check both sides of the held-out-object rule through the shipped generation CLI."""

import os
import subprocess
import tempfile
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from common import STAGE, WORK, OUT, read, save

FOREGROUND = "sem_Teapot_5a471458da447600fea9cf313bd7758b"
TEST = "sem_SkateBoard_d31aaca67fd8ef1827d17dabad15093"
ALIAS = "018211629c3443f5b2260120b2917bab"


def run(case):
    name, target, context, accepted = case
    dst = temp / name
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        in [
            "HOME",
            "PATH",
            "LANG",
            "LC_ALL",
            "TMPDIR",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OMP_NUM_THREADS",
        ]
    }
    args = [
        sys.executable,
        "-B",
        str(STAGE / "code/make_scene.py"),
        "--budget",
        "3",
        "--out",
        str(dst),
        "--seed",
        "420",
        "--objects",
        "4",
        "--container",
        "tray",
        "--structure",
        "scatter",
        "--packing",
        "0.21",
        "--target",
        target,
    ]
    if context:
        args += ["--background", context]
    launch = subprocess.run(args, capture_output=True, text=True, env=env, cwd=temp)
    if not accepted:
        assert (
            launch.returncode == 2
            and "training-only placement bank" in launch.stderr
            and not dst.exists()
        ), (name, launch.stderr[-600:])
        return dict(case=name, blocked=True)
    if launch.returncode:
        raise ValueError(name, launch.stderr[-850:])
    s = read(dst / "scene.json")
    assert s["items"][s["focus_instance"]]["oid"] == target
    with np.load(dst / "attempts.npz") as z:
        tried = set(z["target"])
        assert tried == set(s["targets"]) == set(np.flatnonzero(z["offered"]))
        assert all(s["items"][i]["role"] == "train" for i in tried)
        if context:
            assert len(s["context_only"]) == 1
            c = s["context_only"][0]
            assert c not in tried and s["items"][c]["oid"] == context
            if (dst / "positives.npz").exists():
                with np.load(dst / "positives.npz") as pos:
                    assert c not in pos["target"]
        return dict(
            case=name,
            blocked=False,
            candidate_targets=len(tried),
            backgrounds=len(s["context_only"]),
            trials=len(z["target"]),
            positive=s["counts"]["strong"],
        )


if __name__ == "__main__":
    jobs = [
        ("official_as_target", TEST, None, False),
        ("alias_as_target", ALIAS, None, False),
        ("official_as_context", FOREGROUND, TEST, True),
        ("alias_as_context", FOREGROUND, ALIAS, True),
        ("train", FOREGROUND, None, True),
    ]
    with tempfile.TemporaryDirectory(prefix="roles-", dir=WORK / "dev-samples") as d:
        temp = Path(d)
        with ThreadPoolExecutor(5) as pool:
            report = list(pool.map(run, jobs))
    print(report)
    save(OUT / "receipts/factory-roles-v2.json", report)
