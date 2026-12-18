"""Recompile the shipped kernel and execute representative trajectories for every layout and target scale.

Every trial in both holdouts is re-executed. Training includes one trial per scene
(prefer a passing result), one passing occurrence for every successful asset scale,
one appearance for each remaining target scale, and a paired focus trial for each twin.
"""

import argparse
import csv
import hashlib
import io
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from pathlib import Path
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import h5py
import numpy as np


def read(p):
    return json.loads(p.read_bytes())


def lines(tag):
    return [json.loads(v) for v in (root / "scenes" / (tag + ".jsonl")).read_text().splitlines()]


def offered(tag):
    rows = lines(tag)
    with h5py.File(io.BytesIO((root / "shards" / (tag + ".h5")).read_bytes()), "r") as h:
        g = h["grasps"]
        oi = g["observation_index"][:]
        attempt = g["attempt_index"][:]
    first = {}
    for s in rows:
        i = s["id"]
        n = s["n"]
        t = s["observation_begin"]
        for j in s.get("targets", range(n)):
            first.setdefault(s["assets"][j], (i, j, None))
        use = np.where((oi >= t) & (oi < t + n))[0]
        for k in use:
            j = int(oi[k] - t)
            asset = s["assets"][j]
            if first[asset][2] is None:
                first[asset] = (i, j, int(attempt[k]))
    return first


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(tag):
    from playback import Replay, recorded_closed

    rows = lines(tag)
    counts = Counter()
    peak = 0.0
    diff = 0.0
    selected = set()
    passing = set()
    with h5py.File(io.BytesIO((root / "rollouts" / (tag + ".h5")).read_bytes()), "r") as h:
        for s in rows:
            sid = s["id"]
            group = h[f"{sid:06d}"]
            items = [catalog[str(k)] for k in s["assets"]]
            z = {
                k: group[k][:]
                for k in (
                    "target",
                    "ctrl",
                    "entry",
                    "lift",
                    "phase",
                    "axes",
                    "status",
                    "strict",
                    "metrics",
                    "ptr",
                    "states",
                )
            }
            if s["split"] != "train":
                use = set(range(len(z["target"])))
            else:
                ok = np.where(z["strict"])[0]
                moved = np.where(z["status"] == 0)[0]
                pool = (
                    ok if len(ok) else moved if len(moved) else np.array([np.argmax(np.diff(z["ptr"]))])
                )
                use = {int(pool[(sid * 13 + 7) % len(pool)])}
                if sid in matched:
                    use.add(matched[sid])
            for slot, k in extra.get(sid, []):
                use.add(k if k is not None else int(np.where(z["target"] == slot)[0][0]))
            sim = Replay(s, items, root / "assets/objects", root / "assets/sharpa/right_kp.xml", lib)
            for k in sorted(use):
                j = int(z["target"][k])
                asset = s["assets"][j]
                status, metrics, axes, phase, trace = sim.execute(
                    j, z["ctrl"][k], float(z["entry"][k]), float(z["lift"][k]),
                    closed_loop=recorded_closed(z["phase"][k]),
                )
                if (
                    status != z["status"][k]
                    or not np.array_equal(axes, z["axes"][k])
                    or not np.array_equal(phase, z["phase"][k])
                ):
                    raise ValueError(
                        (sid, k, "outcome or six-axis mismatch", status, int(z["status"][k]))
                    )
                start, end = z["ptr"][k : k + 2]
                truth = z["states"][start:end]
                if truth.shape != trace.shape:
                    raise ValueError((sid, k, "state count"))
                d = float(np.max(abs(trace - truth)))
                v = float(np.max(abs(metrics - z["metrics"][k])))
                if (
                    not np.isfinite(d)
                    or d > 2e-6
                    or not np.allclose(metrics, z["metrics"][k], atol=2e-6, rtol=1e-5)
                ):
                    raise ValueError((sid, k, "state or metric mismatch", d, v))
                peak = max(peak, d)
                diff = max(diff, v)
                selected.add(asset)
                if z["strict"][k]:
                    passing.add(asset)
                counts.update(
                    trials=1,
                    frames=len(trace),
                    positive=int(z["strict"][k]),
                    extracted=int(status == 0),
                    stress_branches=6 * int(status == 0),
                )
            counts["scenes"] += 1
            counts["solved_scenes"] += int(any(z["strict"][k] for k in use))
    return dict(
        tag=tag,
        metrics=counts,
        pose_max=peak,
        metric_max=diff,
        selected=sorted(selected),
        passing=sorted(passing),
    )


def launch(args):
    global root, extra, matched, catalog, lib
    start = time.monotonic()
    root = args.root.resolve()
    if args.out.resolve().is_relative_to(root):
        raise ValueError("use an output path outside the release")
    args.out.mkdir(exist_ok=True, parents=True)
    subprocess.run(
        ["bash", str(root / "code/build_native.sh"), sys.executable],
        env={**os.environ, "SRC": str(root / "code"), "WORK": str(args.out)},
        check=True,
    )
    lib = args.out / "replay.so"
    sys.path.insert(0, str(root / "code"))
    catalog = read(root / "assets/catalog.json")
    m = read(root / "manifest.json")
    tags = [
        f"{p['split']}-{i // 50:04d}" for p in m["partitions"] for i in range(p["start"], p["end"], 50)
    ]
    identities = {}
    with ThreadPoolExecutor(10) as pool:
        for group in pool.map(offered, tags):
            for asset, slot in group.items():
                if asset not in identities or (identities[asset][2] is None and slot[2] is not None):
                    identities[asset] = slot
    extra = defaultdict(list)
    for sid, j, k in identities.values():
        extra[sid].append((j, k))
    matched = {}
    with (root / "reports/matched.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            for key in ["sparse", "packed"]:
                matched[int(r[key + "_id"])] = int(r[key + "_attempt"])
    assert len(matched) == 12000
    print(
        "assets",
        len(identities),
        "pair arms",
        len(matched),
        "blocks",
        len(tags),
        "time",
        round(time.monotonic() - start, 2),
        flush=True,
    )
    summary = defaultdict(Counter)
    maxp = 0.0
    maxm = 0.0
    checked = set()
    positive = set()
    bad = {}

    def store(p, record):
        temp = p.with_suffix(".tmp")
        temp.write_text(json.dumps(record, separators=(",", ":"), allow_nan=False))
        temp.replace(p)

    ident = {
        f: digest(root / f)
        for f in (
            "code/replay.cpp",
            "code/playback.py",
            "code/world.py",
            "code/containers.py",
            "assets/catalog.json",
            "reports/matched.csv",
        )
    }
    lock = args.out / "inputs.json"
    if lock.exists() and read(lock) != ident:
        raise ValueError("run identity changed")
    store(lock, ident)
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as ex:
        futures = {}
        ready = []
        for tag in tags:
            out = args.out / (tag + ".json")
            if out.exists():
                ready.append((tag, read(out)))
            else:
                futures[ex.submit(check, tag)] = tag

        def stream():
            yield from ready
            for job in as_completed(futures):
                tag = futures[job]
                try:
                    record = job.result()
                    store(args.out / (tag + ".json"), record)
                    yield tag, record
                except Exception as exc:
                    bad[tag] = repr(exc)
                    print("FAIL", tag, repr(exc), flush=True)
                    if len(bad) > 5:
                        for q in futures:
                            q.cancel()
                        raise

        for n, (tag, value) in enumerate(stream(), 1):
            checked.update(value["selected"])
            positive.update(value["passing"])
            summary[tag.split("-")[0]].update(value["metrics"])
            maxp = max(maxp, value["pose_max"])
            maxm = max(maxm, value["metric_max"])
            if n % 25 == 0 or n == 1 or n == len(tags):
                print(
                    n,
                    len(tags),
                    sum(z["trials"] for z in summary.values()),
                    maxp,
                    len(bad),
                    round(time.monotonic() - start, 2),
                    flush=True,
                )
    if bad:
        raise RuntimeError(bad)
    assert checked == set(identities) and positive == {
        k for k, v in identities.items() if v[2] is not None
    }
    for key, counts in summary.items():
        assert (
            counts["scenes"] == m[key]["scenes"] and counts["solved_scenes"] == m[key]["solved_scene"]
        )
        if key != "train":
            assert counts["trials"] == m[key]["attempts"]
    evidence = dict(
        assets=len(checked),
        successful_assets=len(positive),
        by_split=summary,
        total=sum(summary.values(), Counter()),
        inputs=ident,
        matched_arms=len(matched),
        max_state_error=maxp,
        max_metric_error=maxm,
        failed_blocks=0,
        elapsed=round(time.monotonic() - start, 2),
    )
    store(args.out / "summary.json", evidence)
    print(evidence, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=12)
    if not __debug__:
        ap.error("enable checks")
    launch(ap.parse_args())
